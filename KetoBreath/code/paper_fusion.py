"""Paper-aligned direct fusion experiment; independent of UAFT forecasting.
Temporal variance is an observable variability proxy, not posterior feature
variance. SHAP is exact only in the gated representation. No clinical claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from train import split_subjects,build_split,classification,json_safe,GASES,INPUTS
from utils import BreathQualityScore,fit_std_scale
from hbki import LocalAttentionHBKI,compute_metrics
import joblib
ROOT=Path(__file__).resolve().parents[1]
METHODS=['acetone_only','CGF','context','BQS','QMF']
def features(split,bqs,method):
    x=split['X'].astype(float); gas=x[:,:,:5]; q=x[:,:,[6,5,7,8,9]]
    quality=bqs.transform(q)
    # same historical window and target for all methods
    means=gas.mean(1); var=gas.var(1)
    if method=='acetone_only': return means[:,:1],var[:,:1],['acetone_mean']
    names=[k+'_mean' for k in GASES]
    if method=='CGF': return means,var,names
    context=q.mean(1)
    cn=['co2','flow','humidity','temperature','stability']
    if method=='context': return np.column_stack([means,context]),var,names+cn
    total=quality.sum(1)[:,None]
    weighted=np.divide((gas*quality[:,:,None]).sum(1),total,out=means.copy(),where=total>1e-8)
    v=np.divide(((gas-weighted[:,None,:])**2*quality[:,:,None]).sum(1),total,out=var.copy(),where=total>1e-8)
    return np.column_stack([weighted,context,quality.mean(1)]),v,names+cn+['BQS']
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'data/v2/breath_simulation.npz');p.add_argument('--output',type=Path,default=ROOT/'results/v3/paper_fusion');p.add_argument('--seed',type=int,default=20261128);p.add_argument('--window',type=int,default=30);p.add_argument('--stride',type=int,default=10);p.add_argument('--skip-robustness',action='store_true');a=p.parse_args()
    with np.load(a.data,allow_pickle=False) as f: data={k:f[k] for k in INPUTS+['subject_id','trajectory','betaHB_mM','time_minutes']}
    ids=split_subjects(data,a.seed); splits={k:build_split(data,v,a.window,a.stride) for k,v in ids.items()}
    tr=splits['hbki_train']; val=splits['val']; te=splits['test']
    bqs=BreathQualityScore().fit(tr['X'][:,:,[6,5,7,8,9]].reshape(-1,5))
    out=a.output;out.mkdir(parents=True,exist_ok=True); results={}; saved={'beta_true':te['beta'],'subject_id':te['subject'],'target_row':te['row']}; models={}
    for name in METHODS:
        X,V,names=features(tr,bqs,name); model=LocalAttentionHBKI(name=='QMF').fit(X,V,tr['beta']); models[name]=model
        xv,vv,_=features(val,bqs,name); xt,vt,_=features(te,bqs,name)
        pm,ps=model.predict(xt,vt); vm,vs=model.predict(xv,vv)
        scale=fit_std_scale(val['beta'],vm,vs)
        r=compute_metrics(te['beta'],pm,ps*scale);r.update(classification(val['beta'],vm,te['beta'],pm));r['uncalibrated']=compute_metrics(te['beta'],pm,ps);r['std_scale']=scale;results[name]=r
        saved[name+'_mean']=pm;saved[name+'_std']=ps*scale;saved[name+'_raw_std']=ps;saved[name+'_val_mean']=vm;saved[name+'_val_std']=vs
        if name=='QMF':
            shap,base=model.explain(xt,vt,model.design(X,V));saved.update(shap_values=shap,shap_base=base,shap_feature_names=np.array(names))
    saved['val_beta']=val['beta'];saved['val_subject']=val['subject']; robust=[]
    if not a.skip_robustness:
        from sklearn.metrics import roc_auc_score
        sd=tr['X'][:,:,:5].std(axis=(0,1)); rng=np.random.default_rng(a.seed+1); noise=rng.normal(size=(len(data['subject_id']),5))
        for kind in ['noise','drift']:
            for level in [0,.05,.1,.2,.3]:
                d=dict(data)
                for i,k in enumerate(GASES):
                    raw=data[k].copy()
                    for sid in ids['test']:
                        ix=np.flatnonzero(data['subject_id']==sid);ix=ix[np.argsort(data['time_minutes'][ix])];raw[ix]=np.maximum(0,raw[ix]+level*sd[i]*(noise[ix,i] if kind=='noise' else np.linspace(0,1,len(ix))))
                    d[k]=raw
                cs=build_split(d,ids['test'],a.window,a.stride)
                assert np.array_equal(cs['row'],te['row'])
                for name in METHODS:
                    X,V,_=features(cs,bqs,name);m,s=models[name].predict(X,V);s*=results[name]['std_scale'];key=f'{kind}_{level}_{name}';saved[key+'_mean']=m;saved[key+'_std']=s
                    robust.append(dict(kind=kind,level=level,method=name,auc=roc_auc_score(te['beta']>.5,m),**compute_metrics(te['beta'],m,s)))
    np.savez_compressed(out/'predictions.npz',**saved);joblib.dump({'models':models,'bqs':bqs,'metrics':results},out/'models.joblib')
    (out/'metrics.json').write_text(json.dumps(json_safe(dict(metrics=results,subject_splits=ids,robustness=robust,config=vars(a)|{'data':str(a.data),'output':str(a.output)})),indent=2,allow_nan=False))
    print(pd.DataFrame(results).T[['r2','auc','ece','coverage_90']]); print('Saved',out)
if __name__=='__main__':main()
