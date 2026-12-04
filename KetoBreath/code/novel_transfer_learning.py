"""UGTL: uncertainty-guided cross-subject Bayesian prediction.

No synthetic model or target-subject blood labels are used for fitting.
Contemporaneous breath-to-blood estimation, not future blood forecasting.
Predictive intervals and proper scores use a moment-matched Gaussian
approximation to the expert mixture. All hyperparameters are fixed a priori.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, cdist
from scipy.special import logsumexp
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import (load_peerj_dataset, compute_r2, calibration_curve,
                   expected_calibration_error, prediction_interval_coverage,
                   mean_prediction_interval_width, gaussian_nll, gaussian_crps,
                   interval_score)

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('pooled', 'uniform', 'similarity_only', 'uncertainty_only', 'ugtl', 'gate_only', 'ugtl_gate')


def create_features_breath_only(breath_ppm, window_len=10, timestamp=None,
                                history_hours=48., gap_hours=24.):
    """Raw breath, causal rolling mean/std and time-normalized change.

    timestamp is numeric seconds (as returned by utils.load_peerj_dataset).
    At equal timestamps use no other same-time record; no future readings.
    Without timestamps, use observation-based history and first difference.
    """
    x = np.asarray(breath_ppm, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite breath vector')
    if not isinstance(window_len, (int, np.integer)) or window_len < 1:
        raise ValueError('window_len must be a positive integer')
    if not np.isfinite([history_hours, gap_hours]).all() or min(history_hours, gap_hours) <= 0:
        raise ValueError('History and gap limits must be positive and finite')
    t = None if timestamp is None else np.asarray(timestamp, dtype=float)
    if t is not None and (t.shape != x.shape or not np.isfinite(t).all() or np.any(np.diff(t)<0)):
        raise ValueError('Timestamps must be aligned, finite and sorted')
    out = np.empty((len(x), 4))
    for i in range(len(x)):
        if t is None:
            idx = np.arange(max(0,i-window_len+1),i)
            prev = i-1
            delta = x[i]-x[prev] if prev>=0 else 0.
        else:
            end = np.searchsorted(t,t[i],side='left')
            start = np.searchsorted(t,t[i]-history_hours*3600,side='left')
            idx = np.arange(start,end)
            # Reset after the most recent long gap in the available history.
            if idx.size:
                gaps = np.flatnonzero(np.diff(np.r_[t[idx],t[i]]) > gap_hours*3600)
                if gaps.size:
                    idx = idx[gaps[-1]+1:]
            prev = idx[-1] if idx.size else -1
            delta = (x[i]-x[prev])/((t[i]-t[prev])/3600) if prev>=0 else 0.
            idx = idx[-(window_len-1):] if window_len>1 else idx[:0]
        h = np.r_[x[idx],x[i]]
        out[i] = (x[i], h.mean(), h.std(), delta)
    return out


def prepare(data, window_len=10, history_hours=48., gap_hours=24.):
    ids = np.asarray(data['user_id'])
    t = np.asarray(data['timestamp'],float)
    x = np.asarray(data['breath_ppm'],float)
    y = np.asarray(data['blood_mM'],float)
    if ids.ndim!=1 or not len(ids) or any(a.shape!=ids.shape for a in (t,x,y)):
        raise ValueError('Dataset arrays must be aligned vectors')
    if not all(np.isfinite(a).all() for a in (t,x,y)):
        raise ValueError('Nonfinite dataset values')
    order=np.lexsort((t,ids)); ids,t,x,y=(a[order] for a in (ids,t,x,y))
    unique=np.unique(ids)
    if len(unique)<3 or any(np.sum(ids==sid)<5 for sid in unique):
        raise ValueError('Require >=3 subjects and >=5 measurements per subject')
    X=np.empty((len(ids),4))
    for sid in unique:
        mask=ids==sid
        X[mask]=create_features_breath_only(x[mask],window_len,t[mask],history_hours,gap_hours)
    return X,y,ids,t


def mixture(means, stds, log_weights):
    w=np.exp(log_weights-logsumexp(log_weights,axis=1,keepdims=True))
    mean=np.sum(w*means,axis=1)
    var=np.sum(w*(stds**2+(means-mean[:,None])**2),axis=1)
    return mean,np.sqrt(np.maximum(var,1e-12))


def _fold(X,y,ids,tr,te,strengths):
    scaler=StandardScaler().fit(X[tr]); A=scaler.transform(X[tr]); B=scaler.transform(X[te]); train_ids=ids[tr]
    pooled=BayesianRidge().fit(A,y[tr]); p,s=pooled.predict(B,return_std=True)
    out={'pooled':np.column_stack((p,np.maximum(s,1e-6)))}
    d=pdist(A); d=d[d>1e-8]; bandwidth=max(float(np.median(d)) if d.size else 1.,1e-6)
    means=[]; stds=[]; similarities=[]; gated={a:([],[]) for a in strengths}
    from scipy.special import expit
    for source in np.unique(train_ids):
        mask=train_ids==source; local=StandardScaler().fit(A[mask]); model=BayesianRidge().fit(local.transform(A[mask]),y[tr][mask]); Z=local.transform(B)
        p,s=model.predict(Z,return_std=True); means.append(p); stds.append(np.maximum(s,1e-6))
        u=np.abs(Z)*np.sqrt(np.maximum(np.diag(model.sigma_),0))
        for a,(gm,gs) in gated.items():
            p,s=model.predict(Z*(2*expit(-a*u)),return_std=True); gm.append(p); gs.append(np.maximum(s,1e-6))
        similarities.append(logsumexp(-cdist(B,A[mask],'sqeuclidean')/(2*bandwidth**2),axis=1)-np.log(mask.sum()))
    M,S,L=map(np.column_stack,(means,stds,similarities)); R=-np.log(S)
    for key,w in [('uniform',np.zeros_like(L)),('similarity_only',L),('uncertainty_only',R),('ugtl',L+R)]:
        out[key]=np.column_stack(mixture(M,S,w))
    for a,(gm,gs) in gated.items():
        GM,GS=map(np.column_stack,(gm,gs)); out[('gate_only',a)]=np.column_stack(mixture(GM,GS,np.zeros_like(L))); out[('ugtl_gate',a)]=np.column_stack(mixture(GM,GS,L-np.log(GS)))
    return out


def evaluate(data, window_len=10, history_hours=48., gap_hours=24., gate_choices=None):
    X,y,ids,t=prepare(data,window_len,history_hours,gap_hours); unique=np.unique(ids)
    predictions={k:np.full((len(y),2),np.nan) for k in METHODS}
    for sid in unique:
        tr=ids!=sid; te=~tr; candidates=(0.,.25,.5,1.,2.,4.); keys=('gate_only','ugtl_gate')
        # Inner LOSO: subject-balanced MAE, no outer labels used. Zero is a valid no-gate choice.
        scores={(k,a):[] for k in keys for a in candidates}
        for inner in unique[unique!=sid]:
            it=tr & (ids!=inner); iv=ids==inner
            fold=_fold(X,y,ids,it,iv,candidates)
            for k,a in scores: scores[k,a].append(np.mean(np.abs(y[iv]-fold[k,a][:,0])))
        chosen={k:min(candidates,key=lambda a:(np.mean(scores[k,a]),a)) for k in keys}
        fold=_fold(X,y,ids,tr,te,tuple(set(chosen.values())))
        for k in METHODS: predictions[k][te]=fold[(k,chosen[k])] if k in keys else fold[k]
        if gate_choices is not None: gate_choices.append(dict(subject=int(sid),**chosen))
    if not all(np.isfinite(p).all() for p in predictions.values()): raise RuntimeError('Incomplete predictions')
    return y,ids,t,predictions


def uncertainty_weighted_transfer_learning(data, window_len=10):
    y,_,_,p=evaluate(data,window_len)
    return p['ugtl'][:,0],y,p['ugtl'][:,1]


def standard_leave_one_out(data, window_len=10):
    y,_,_,p=evaluate(data,window_len)
    return p['pooled'][:,0],y,p['pooled'][:,1]


def metrics(y,p):
    m,s=p.T
    return dict(r2=compute_r2(y,m),mae=float(np.mean(abs(y-m))),
                rmse=float(np.sqrt(np.mean((y-m)**2))),
                ece=expected_calibration_error(y,m,s),
                coverage=prediction_interval_coverage(y,m,s),
                interval_width=mean_prediction_interval_width(s),
                nll=gaussian_nll(y,m,s),crps=gaussian_crps(y,m,s),
                interval_score=interval_score(y,m,s))


def paired_bootstrap(y,ids,p,n_boot=1000,seed=42):
    """Resample entire subjects, retaining all observations and pairing methods.
    Conditional on fitted LOSO predictions; does not refit models.
    """
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(ids==sid) for sid in np.unique(ids)]
    keys=('r2','mae','rmse','ece','coverage','interval_width','nll','crps','interval_score')
    draws={k:[] for k in keys}
    for _ in range(n_boot):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        a=metrics(y[ix],p['ugtl'][ix]); b=metrics(y[ix],p['pooled'][ix])
        for k in keys: draws[k].append(a[k]-b[k])
    return {k:np.nanpercentile(v,[2.5,97.5]).tolist() for k,v in draws.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data/peerj-08-9969-s006.txt')
    ap.add_argument('--output',type=Path,default=ROOT/'results/v3/real')
    ap.add_argument('--window-len',type=int,default=10)
    ap.add_argument('--history-hours',type=float,default=48.)
    ap.add_argument('--gap-hours',type=float,default=24.)
    ap.add_argument('--bootstrap',type=int,default=1000)
    args=ap.parse_args()
    if args.bootstrap<1: ap.error('--bootstrap must be positive')
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    gate_choices=[]
    y,ids,t,p=evaluate(load_peerj_dataset(args.data),args.window_len,args.history_hours,args.gap_hours,gate_choices)
    pd.DataFrame(gate_choices).to_csv(out/'gate_choices.csv',index=False)
    results={k:metrics(y,v) for k,v in p.items()}
    rows=[]
    for sid in np.unique(ids):
        mask=ids==sid
        for k,v in p.items(): rows.append(dict(subject=int(sid),method=k,n=int(mask.sum()),**metrics(y[mask],v[mask])))
    per=pd.DataFrame(rows); per.to_csv(out/'per_subject_metrics.csv',index=False)
    macro=per.groupby('method')[list(results['pooled'])].mean().to_dict(orient='index')
    ci=paired_bootstrap(y,ids,p,args.bootstrap)
    payload=dict(n_samples=len(y),n_subjects=len(np.unique(ids)),pooled_metrics=results,
                 macro_metrics=macro,paired_subject_bootstrap_delta_ugtl_minus_pooled_95ci=ci,
                 config=dict(window_len=args.window_len,history_hours=args.history_hours,gap_hours=args.gap_hours,bootstrap=args.bootstrap,seed=42),
                 limitations='Gaussian approximation; conditional bootstrap without refitting; exploratory fixed history settings; cross-subject only; gating uses coefficient uncertainty proxy, strength selected by nested subject-balanced MAE, no outer target labels. Synthetic transfer evaluated separately.')
    def clean(v):
        if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
        if isinstance(v,list): return [clean(x) for x in v]
        if isinstance(v,(float,np.floating)) and not np.isfinite(v): return None
        return v
    (out/'metrics.json').write_text(json.dumps(clean(payload),indent=2,allow_nan=False))
    np.savez_compressed(out/'real_predictions.npz',subject_id=ids,timestamp=t,blood_true=y,
                        **{f'{k}_{q}':v[:,i] for k,v in p.items() for i,q in enumerate(('mean','std'))})
    summary=pd.DataFrame(results).T
    summary.to_csv(out/'real_metrics.csv')
    msg=f'{len(y)} observations, {len(np.unique(ids))} subjects\n'+summary.to_string(float_format=lambda v:f'{v:.5f}')
    (out/'novel_transfer_learning.txt').write_text(msg+'\n\n'+payload['limitations']+'\n')
    print(msg)
    fig,ax=plt.subplots()
    ax.plot([0,1],[0,1],'k--',label='Ideal')
    for k in ('pooled','ugtl'):
        levels,obs=calibration_curve(y,*p[k].T); ax.plot(levels,obs,marker='o',label=k)
    ax.set(xlabel='Nominal coverage',ylabel='Observed coverage',xlim=(0,1),ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(out/'real_calibration.pdf'); plt.close(fig)
    fig,ax=plt.subplots(); ax.scatter(y,p['ugtl'][:,0],s=8,alpha=.4); lo=min(y.min(),p['ugtl'][:,0].min()); hi=max(y.max(),p['ugtl'][:,0].max()); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='Measured blood β-HB (mM)',ylabel='Predicted blood β-HB (mM)'); fig.tight_layout(); fig.savefig(out/'real_predictions.png',dpi=200); plt.close(fig)


if __name__=='__main__':
    main()
