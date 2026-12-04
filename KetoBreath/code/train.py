"""Leakage-controlled synthetic UAFT + HBKI experiment.
Forecast measured gas concentrations one sample ahead; estimate blood beta-HB.
Separate subjects for UAFT fit, HBKI fit, validation and final testing.
Synthetic results are not clinical validation. No oracle features are inputs.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from simulator import save_simulated_data
from uaft import UncertaintyAwareTransformer, heteroscedastic_loss
from hbki import hbki_fit, hbki_predict, compute_metrics, shap_guided_feature_selection, linear_shap_values
from utils import fit_std_scale, create_windows, plot_uaft_accuracy, plot_hbki_uncertainty, plot_ablation

ROOT = Path(__file__).resolve().parent.parent
GASES = ['acetone_ppm', 'ammonia_ppm', 'methane_ppm', 'h2_ppm', 'h2s_ppm']
CONTEXT = ['flow_Lpm', 'co2_pct', 'humidity', 'temperature', 'signal_stability']
INPUTS = GASES + CONTEXT
THRESHOLD = 0.5  # mM; experiment's predefined binary endpoint


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_subjects(data, seed):
    ids = data['subject_id']
    trajectories = data['trajectory']
    groups = {}
    for sid in np.unique(ids):
        labels = np.unique(trajectories[ids == sid])
        if len(labels) != 1:
            raise ValueError('Each subject must have exactly one trajectory.')
        groups.setdefault(str(labels[0]), []).append(int(sid))
    if set(groups) != {'onset', 'recovery', 'normal', 'ketosis'}:
        raise ValueError('All four simulator trajectories are required.')
    rng = np.random.default_rng(seed)
    splits = {k: [] for k in ['uaft_train', 'hbki_train', 'val', 'test']}
    for group in groups.values():
        n = len(group)
        if n < 4:
            raise ValueError('At least four subjects per trajectory are required (16 total).')
        group = rng.permutation(group)
        h = max(1, int(n * .2)); v = max(1, int(n * .1)); t = max(1, int(n * .2))
        a = n-h-v-t
        if a < 1:
            raise ValueError('Insufficient subjects for four independent splits.')
        for key, part in zip(splits, np.split(group, [a, a+h, a+h+v])):
            splits[key].extend(map(int, part))
    combined = sum(splits.values(), [])
    assert len(combined) == len(set(combined)) == len(np.unique(ids))
    return splits


def build_split(data, ids, window, stride):
    parts = []
    for sid in ids:
        ix = np.flatnonzero(data['subject_id'] == sid)
        ix = ix[np.argsort(data['time_minutes'][ix], kind='stable')]
        signals = {k: data[k][ix] for k in INPUTS}
        times = data['time_minutes'][ix]
        if np.any(np.diff(times) <= 0):
            raise ValueError(f'Non-increasing time for subject {sid}')
        X, targets, target_idx = create_windows(signals, window_len=window, step=stride,
            target_keys=GASES, feature_keys=INPUTS, return_indices=True)
        parts.append(dict(X=X.astype(np.float32),
            y=np.column_stack([targets[k] for k in GASES]).astype(np.float32),
            beta=data['betaHB_mM'][ix[target_idx]], time=times[target_idx],
            subject=np.full(len(X), sid), row=ix[target_idx],
            context=X[:, -1, len(GASES):].astype(np.float32)))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError('Nonfinite split data.')
    counts = np.bincount((out['beta'] > THRESHOLD).astype(int), minlength=2)
    if np.any(counts == 0):
        raise ValueError('Every split needs both classes.')
    print(f'{len(ids)} subjects, {len(out["beta"])} windows, class counts {counts}', flush=True)
    return out


def fit_scalers(train):
    X, y = train['X'], train['y']
    xm = X.mean(axis=(0,1), dtype=np.float64).astype(np.float32)
    xs = X.std(axis=(0,1), dtype=np.float64).astype(np.float32)
    ym = y.mean(axis=0); ys = y.std(axis=0)
    return xm, np.where(xs < 1e-6, 1., xs), ym, np.where(ys < 1e-6, 1., ys)


def loader(split, scale, batch, shuffle=False, seed=42):
    xm, xs, ym, ys = scale
    X = torch.from_numpy(((split['X']-xm)/xs).astype(np.float32))
    y = torch.from_numpy(((split['y']-ym)/ys).astype(np.float32))
    return DataLoader(TensorDataset(X,y), batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def train_model(train, val, scale, args, device, deterministic=False):
    seed_all(args.seed)
    config = dict(input_dim=len(INPUTS), num_gas=len(GASES), d_model=args.d_model,
        nhead=4, num_layers=args.layers, dim_feedforward=args.d_model*2,
        ensemble_size=args.ensemble_size, max_seq_len=max(512,args.window))
    model = UncertaintyAwareTransformer(**config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=2)
    tr = loader(train,scale,args.batch_size,True,args.seed)
    va = loader(val,scale,args.batch_size)
    best, state, stale = float('inf'), None, 0
    history = []
    def loss_fn(y,m,lv):
        return torch.nn.functional.mse_loss(m,y) if deterministic else heteroscedastic_loss(y,m,lv)
    for epoch in range(args.epochs):
        model.train(); total = 0.
        for X,y in tr:
            X,y = X.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            m,lv = model(X); loss = loss_fn(y,m,lv)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step(); total += loss.item()*len(X)
        model.eval(); vtotal = 0.
        with torch.no_grad():
            for X,y in va:
                X,y = X.to(device),y.to(device)
                m,lv = model(X); vtotal += loss_fn(y,m,lv).item()*len(X)
        vloss = vtotal/len(val['y'])
        if not np.isfinite(vloss): raise FloatingPointError('Nonfinite validation loss.')
        history.append(dict(epoch=epoch+1, train_loss=total/len(train['y']), val_loss=vloss, lr=opt.param_groups[0]['lr']))
        scheduler.step(vloss)
        print(f'{"MSE" if deterministic else "UAFT"} epoch {epoch+1}: train={history[-1]["train_loss"]:.5f}, val={vloss:.5f}',flush=True)
        if vloss < best:
            best, stale = vloss, 0
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience: break
    model.load_state_dict(state); model.eval()
    return model, config, history


def predict(model, split, scale, args, device, deterministic=False):
    _,_,ym,ys = scale
    means, stds = [],[]
    model.eval()
    with torch.no_grad():
        for X,_ in loader(split,scale,args.batch_size):
            m,lv = model(X.to(device))
            means.append(m.cpu().numpy()*ys+ym)
            if not deterministic:
                stds.append(np.exp(.5*lv.cpu().numpy())*ys)
    mean = np.concatenate(means)
    std = None if deterministic else np.maximum(np.concatenate(stds),1e-8)
    if not np.isfinite(mean).all() or (std is not None and not np.isfinite(std).all()):
        raise FloatingPointError('Nonfinite predictions.')
    return mean,std


def features(pred, split, use_std=True, use_context=True):
    m,s = pred
    columns = [m]; names = [k+'_mean' for k in GASES]
    if use_std:
        if s is None: raise ValueError('No gas uncertainty available.')
        columns.append(s); names += [k+'_std' for k in GASES]
    if use_context:
        columns.append(split['context']); names += CONTEXT
    return np.column_stack(columns),names


def classification(y_val, p_val, y_test, p_test):
    v = (y_val > THRESHOLD).astype(int); t = (y_test > THRESHOLD).astype(int)
    fpr,tpr,thresholds = roc_curve(v,p_val)
    valid = np.isfinite(thresholds)
    threshold = float(thresholds[valid][np.argmax((tpr-fpr)[valid])])
    pred = (p_test >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(t,pred,labels=[0,1]).ravel()
    return dict(auc=float(roc_auc_score(t,p_test)), threshold=threshold,
        sensitivity=float(tp/(tp+fn)), specificity=float(tn/(tn+fp)),
        confusion_matrix=[[int(tn),int(fp)],[int(fn),int(tp)]])


def fit_stage(name, preds, splits, use_std=True, use_context=True, select=True, adaptive=True):
    matrices = {k:features(preds[k],splits[k],use_std,use_context)[0] for k in preds}
    names = features(preds['hbki_train'],splits['hbki_train'],use_std,use_context)[1]
    X = matrices['hbki_train']; y = splits['hbki_train']['beta']
    selected = np.arange(X.shape[1])
    if select:
        initial = hbki_fit(X,y)
        selected = shap_guided_feature_selection(initial,X,feature_names=names,threshold=.02)
    model = hbki_fit(X[:,selected],y) if adaptive else make_pipeline(StandardScaler(),BayesianRidge()).fit(X[:,selected],y)
    def infer(k):
        z = matrices[k][:,selected]
        if adaptive: return hbki_predict(model,z)
        return model[-1].predict(model[0].transform(z),return_std=True)
    pv,sv = infer('val'); pt,st = infer('test')
    metrics = compute_metrics(splits['test']['beta'],pt,st)
    metrics.update(classification(splits['val']['beta'],pv,splits['test']['beta'],pt))
    print(name, 'R2=',metrics['r2'],'AUC=',metrics['auc'],flush=True)
    return dict(model=model, selected=selected, names=names, metrics=metrics, mean=pt,std=st,
                val_mean=pv,val_std=sv, train_matrix=X)


def quality_extension(preds,splits,output):
    """Separate UAFT+quality HBKI extension; no change to original metrics."""
    from utils import BreathQualityScore
    from hbki import LocalAttentionHBKI
    bqs=BreathQualityScore().fit(splits['hbki_train']['X'][:,:,[6,5,7,8,9]].reshape(-1,5))
    def design(key):
        m,s=preds[key]; x=splits[key]['X'].astype(float); g=x[:,:,:5]; q=x[:,:,[6,5,7,8,9]]; b=bqs.transform(q); den=b.sum(1)[:,None]
        w=np.divide((g*b[:,:,None]).sum(1),den,out=g.mean(1),where=den>1e-8)
        return np.column_stack([m,s,w,g.mean(1),q.mean(1),b.mean(1)]),s**2
    tr,tv=design('hbki_train'); va,vv=design('val'); te,sv=design('test'); y=splits['hbki_train']['beta']; vy=splits['val']['beta']; ty=splits['test']['beta']
    report={}; saved={'beta_true':ty,'subject_id':splits['test']['subject'],'target_row':splits['test']['row'],'val_beta':vy}; models={}
    for label,attention in [('ungated',False),('gated',True)]:
        model=LocalAttentionHBKI(attention).fit(tr,tv,y);models[label]=model
        for prop in [False,True]:
            name=label+('_propagated' if prop else '_conditional'); fn=model.predict_propagated if prop else model.predict
            m,s=fn(te,sv); vm,vs=fn(va,vv); factor=fit_std_scale(vy,vm,vs)
            report[name]=compute_metrics(ty,m,s*factor);report[name].update(classification(vy,vm,ty,m));report[name]['uncalibrated']=compute_metrics(ty,m,s);report[name]['scale']=factor
            saved[name+'_mean']=m;saved[name+'_std']=s*factor;saved[name+'_raw_std']=s;saved[name+'_val_mean']=vm;saved[name+'_val_std']=vs
    out=output/'quality_extension';out.mkdir(exist_ok=True);np.savez_compressed(out/'predictions.npz',**saved);joblib.dump(dict(models=models,bqs=bqs,metrics=report),out/'models.joblib');(out/'metrics.json').write_text(json.dumps(json_safe(report),indent=2,allow_nan=False));print('Quality-aware UAFT extension saved',out,flush=True)


def json_safe(value):
    if isinstance(value,dict): return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [json_safe(v) for v in value]
    if isinstance(value,(np.integer,)): return int(value)
    if isinstance(value,(float,np.floating)): return float(value) if np.isfinite(value) else None
    return value


def main(args):
    if min(args.epochs,args.patience,args.batch_size,args.window,args.stride,args.layers,args.ensemble_size,args.threads) < 1 or args.d_model < 4 or args.d_model%4 or args.lr <= 0:
        raise ValueError('Invalid training settings.')
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    path = Path(args.data); output = Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        if path.name != 'breath_simulation.npz': raise FileNotFoundError(path)
        save_simulated_data(output_dir=path.parent,seed=args.seed)
    with np.load(path,allow_pickle=False) as f:
        required = INPUTS+['subject_id','trajectory','betaHB_mM','time_minutes']
        missing = set(required)-set(f.files)
        if missing: raise ValueError(f'Old or incompatible dataset: missing {missing}. Run corrected simulator.py first.')
        data = {k:f[k] for k in required}
    if any(v.ndim != 1 or len(v) != len(data['subject_id']) for v in data.values()):
        raise ValueError('Inconsistent dataset columns.')
    ids = split_subjects(data,args.seed)
    splits = {}
    for k,v in ids.items():
        print(k,flush=True); splits[k] = build_split(data,v,args.window,args.stride)
    scale = fit_scalers(splits['uaft_train'])
    model, config, history = train_model(splits['uaft_train'],splits['val'],scale,args,device)
    preds = {k:predict(model,splits[k],scale,args,device) for k in ['hbki_train','val','test']}
    raw_preds = preds.copy()
    vm,vs = raw_preds['val']
    gas_scale = np.array([fit_std_scale(splits['val']['y'][:,i],vm[:,i],vs[:,i]) for i in range(len(GASES))])
    preds = {k:(m,s*gas_scale) for k,(m,s) in raw_preds.items()}
    quality_extension(preds,splits,output)
    test = splits['test']; gm,gs = preds['test']
    gas_metrics = {k:compute_metrics(test['y'][:,i],gm[:,i],gs[:,i]) for i,k in enumerate(GASES)}
    persistence = {k:compute_metrics(test['y'][:,i],test['X'][:,-1,i]) for i,k in enumerate(GASES)}
    full = fit_stage('Full UAFT + HBKI',preds,splits)
    # Matched no-selection comparisons isolate feature groups/weighting; full selected vs unselected tests selection.
    variants = {'Full UAFT + HBKI':full,
        'All features, no selection':fit_stage('All features, no selection',preds,splits,select=False),
        'No uncertainty features':fit_stage('No uncertainty features',preds,splits,use_std=False,select=False),
        'No context features':fit_stage('No context features',preds,splits,use_context=False,select=False),
        'Fixed weights':fit_stage('Fixed weights',preds,splits,select=False,adaptive=False)}
    det_history = None
    if not args.skip_deterministic:
        det,dc,det_history = train_model(splits['uaft_train'],splits['val'],scale,args,device,True)
        dp = {k:predict(det,splits[k],scale,args,device,True) for k in preds}
        variants['MSE UAFT + HBKI'] = fit_stage('MSE UAFT + HBKI',dp,splits,use_std=False,select=False)
        torch.save(dict(state_dict=det.state_dict(),config=dc,scale=tuple(torch.from_numpy(a) for a in scale)),output/'deterministic_uaft.pth')
    ablation = {k:v['metrics'] for k,v in variants.items()}
    # Per-subject regression metrics; AUC not reported for single-class subjects.
    per_subject = {str(sid):compute_metrics(test['beta'][test['subject']==sid],full['mean'][test['subject']==sid],full['std'][test['subject']==sid]) for sid in ids['test']}
    # Frozen-model robustness: additive noise or linear drift on measured gas inputs only.
    robust = []
    if not args.skip_robustness:
        rng = np.random.default_rng(args.seed+1)
        noise = rng.standard_normal((len(data['subject_id']),len(GASES))).astype(np.float32)
        # Perturb each raw observation once, then recreate windows (overlaps stay consistent).
        for kind in ['noise','drift']:
            for level in [0.,.05,.10,.20,.30]:
                corrupted = dict(data)
                for i,k in enumerate(GASES):
                    raw = data[k].copy()
                    for sid in ids['test']:
                        ix = np.flatnonzero(data['subject_id']==sid)
                        ix = ix[np.argsort(data['time_minutes'][ix],kind='stable')]
                        perturb = noise[ix,i] if kind=='noise' else np.linspace(0,1,len(ix))
                        raw[ix] = np.maximum(raw[ix]+level*scale[1][i]*perturb,0)
                    corrupted[k] = raw
                cs = build_split(corrupted,ids['test'],args.window,args.stride)
                cp = predict(model,cs,scale,args,device)
                cp = (cp[0],cp[1]*gas_scale)
                X,_ = features(cp,cs)
                pm,ps = hbki_predict(full['model'],X[:,full['selected']])
                metrics = compute_metrics(test['beta'],pm,ps)
                # Threshold frozen from clean validation, no threshold refitting on corruption.
                labels = (test['beta']>THRESHOLD).astype(int)
                decisions = (pm>=full['metrics']['threshold']).astype(int)
                tn,fp,fn,tp = confusion_matrix(labels,decisions,labels=[0,1]).ravel()
                robust.append(dict(kind=kind,level=level,auc=float(roc_auc_score(labels,pm)),
                    sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)),**metrics))
    shap,base = linear_shap_values(full['model'],features(preds['test'],test)[0][:,full['selected']],full['train_matrix'][:,full['selected']])
    selected_names = [full['names'][i] for i in full['selected']]
    report = dict(config=vars(args),device=str(device),subject_splits=ids,gas_metrics=gas_metrics,
        gas_metrics_uncalibrated={k:compute_metrics(test['y'][:,i],gm[:,i],raw_preds['test'][1][:,i]) for i,k in enumerate(GASES)}, gas_std_scale=gas_scale,
        persistence=persistence,hbki=full['metrics'],ablation=ablation,per_subject=per_subject,
        selected_features=selected_names,robustness=robust,history=history,deterministic_history=det_history,
        target='blood beta-HB (mM)',gas_target='next observed gas concentration (ppm)',
        calibration='marginal Gaussian interval calibration', stacking='disjoint subject sets',
        robustness_note='Perturbation magnitude in UAFT training input standard deviations; synthetic only.')
    safe = json_safe(report)
    (output/'metrics.json').write_text(json.dumps(safe,indent=2,allow_nan=False))
    (output/'summary.txt').write_text(json.dumps({k:safe[k] for k in ['gas_metrics','hbki','ablation','selected_features']},indent=2))
    np.savez_compressed(output/'test_predictions.npz',subject_ids=test['subject'],time_minutes=test['time'],
        target_row=test['row'],beta_true=test['beta'],beta_mean=full['mean'],beta_std=full['std'],
        gas_true=test['y'],gas_mean=gm,gas_std=gs,gas_raw_std=raw_preds['test'][1],gas_val_true=splits['val']['y'],gas_val_mean=vm,gas_val_raw_std=vs,gas_std_scale=gas_scale,acetone_true=test['y'][:,0],acetone_mean=gm[:,0],acetone_std=gs[:,0],
        threshold=full['metrics']['threshold'],shap_values=shap,shap_base=base,shap_feature_names=np.array(selected_names))
    torch.save(dict(state_dict=model.state_dict(),config=config,scale=tuple(torch.from_numpy(a) for a in scale),
        feature_keys=INPUTS,target_keys=GASES,window=args.window,gas_std_scale=torch.from_numpy(gas_scale)),output/'best_uaft.pth')
    joblib.dump(dict(model=full['model'],selected=full['selected'],feature_names=full['names'],threshold=full['metrics']['threshold']),output/'hbki.joblib')
    idx = np.flatnonzero(test['subject']==ids['test'][0])[:200]
    plot_uaft_accuracy(test['time'][idx],test['y'][idx,0],gm[idx,0],gs[idx,0],output/'uaft_accuracy.png')
    plot_hbki_uncertainty(test['time'][idx],test['beta'][idx],full['mean'][idx],full['std'][idx],output/'hbki_uncertainty.png',ylabel='Blood beta-HB (mM)')
    plot_ablation(ablation,output/'ablation.pdf')
    print(f'Finished. Results: {output.resolve()}',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=str(ROOT/'data'/'v2'/'breath_simulation.npz'))
    p.add_argument('--output-dir',default=str(ROOT/'results'/'v3'))
    p.add_argument('--epochs',type=int,default=20); p.add_argument('--patience',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=128); p.add_argument('--window',type=int,default=30)
    p.add_argument('--stride',type=int,default=5); p.add_argument('--d-model',type=int,default=32)
    p.add_argument('--layers',type=int,default=2); p.add_argument('--ensemble-size',type=int,default=3)
    p.add_argument('--lr',type=float,default=.0003); p.add_argument('--seed',type=int,default=20261128)
    p.add_argument('--threads',type=int,default=4); p.add_argument('--cpu',action='store_true')
    p.add_argument('--skip-deterministic',action='store_true'); p.add_argument('--skip-robustness',action='store_true')
    main(p.parse_args())
