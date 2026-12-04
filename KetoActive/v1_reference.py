"""KetoActive: retrospective sequential reference acquisition. Research only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

BUDGETS=(0,1,3,5,10)
POLICIES=('first','random','periodic','uncertainty','diversity','information','active','active_dynamic','active_intercept')
HORIZON=20 # fixed acquisition window; all policies evaluated after this window

def prepare(path):
    d=pd.read_csv(path,sep=r'\s+',header=None,comment='#')
    if d.shape[1]!=5: raise ValueError('Expected five columns: ID time BHB intermediate acetone')
    d.columns=['id','time','y','unused','a']
    for c in ['time','y','a']: d[c]=pd.to_numeric(d[c],errors='coerce')
    # permit a single textual header, reject other malformed rows
    if d[['time','y','a']].iloc[0].isna().any(): d=d.iloc[1:].copy()
    if d[['id','time','y','a']].isna().any().any() or not np.isfinite(d[['time','y','a']]).all().all() or (d[['y','a']]<0).any().any(): raise ValueError('Invalid measurements')
    return d.groupby(['id','time'],as_index=False)[['y','a']].mean().sort_values(['id','time']).reset_index(drop=True)

def design(a): return np.column_stack([np.ones(len(a)),np.log1p(a)])

def fit(d):
    # empirical Bayes approximation: shrink individual coefficients toward population
    X=design(d.a.to_numpy()); y=d.y.to_numpy(); m=Ridge(alpha=1,fit_intercept=False).fit(X,y).coef_
    co=[]; errors=[]; variances=[]
    for _,g in d.groupby('id'):
        x=design(g.a.to_numpy()); yy=g.y.to_numpy(); inv=np.linalg.inv(x.T@x+np.eye(2)); b=inv@(x.T@yy+m); co.append(b); e=yy-x@b; errors.extend(e); variances.append(inv)
    noise=max(float(np.mean(np.square(errors))),.01)
    # approximate subtraction of estimation covariance; positive eigenvalue floor
    cov=np.cov(np.array(co).T)-noise*np.mean(variances,axis=0); v,U=np.linalg.eigh(cov); P=(U*np.maximum(v,.005))@U.T
    return m,P,noise,X

def replay(g,prior,budget,policy,seed=0,threshold=.15):
    m,P,R,source=prior; m=m.copy(); P=P.copy(); x=design(g.a.to_numpy()); y=g.y.to_numpy(); t=g.time.to_numpy(); rng=np.random.default_rng(seed); queried=[]; rows=[]; k=0
    # fixed reference distribution from training subjects; no future test features
    M=source.T@source/len(source)
    if policy=='active_intercept': P[1,:]=0; P[:,1]=0
    for i,h in enumerate(x):
        if policy=='active_dynamic' and i: P+=np.eye(2)*.0005*min(max((t[i]-t[i-1])/3600,0),48)
        pred=max(0,float(h@m)); var=float(h@P@h); gain=float(h@P@M@P@h/(R+var)); relative=gain/max(float(np.trace(M@P)),1e-12)
        remaining=budget-k; slots=HORIZON-i; q=False
        if remaining>0 and slots>0:
            if slots<=remaining: q=True
            elif policy=='first': q=True
            elif policy=='random': q=rng.random()<remaining/slots
            elif policy=='periodic': q=i in np.floor(np.arange(budget)*HORIZON/budget).astype(int)
            elif policy=='uncertainty': q=var>R
            elif policy=='diversity': q=not queried or min(abs(h[1]-z) for z in queried)>.5
            elif policy=='information': q=relative>threshold
            else: q=relative>threshold*(1-remaining/slots)
        rows.append(dict(id=g.id.iloc[0],time=t[i],index=i,y=y[i],pred=pred,query=int(q),budget=budget,method=policy,seed=seed,phase='evaluation' if i>=HORIZON else 'acquisition'))
        if q:
            K=P@h/(R+var); m+=K*(y[i]-h@m); P-=np.outer(K,h@P); P=(P+P.T)/2; queried.append(h[1]); k+=1
    assert k==budget
    return rows

def tune(train,budget,policy):
    # inner subject-disjoint validation of fixed small threshold grid
    scores={v:[] for v in (.05,.15,.3,.5)}
    for sid,g in train.groupby('id'):
        prior=fit(train[train.id!=sid])
        for v in scores:
            p=pd.DataFrame(replay(g,prior,budget,policy,threshold=v)); p=p[p.phase=='evaluation']; scores[v].append(abs(p.y-p.pred).mean())
    return min(scores,key=lambda v:np.mean(scores[v]))

def experiment(d,quick=False):
    if d.id.nunique()<4 or d.groupby('id').size().min()<=HORIZON: raise ValueError('Need >=4 subjects and >20 observations per subject')
    rows=[]
    for sid,g in d.groupby('id'):
        train=d[d.id!=sid]; prior=fit(train); print('LOSO',sid,flush=True)
        for b in BUDGETS:
            for p in (POLICIES if b else ('first',)):
                v=tune(train,b,p) if not quick and p in ('information','active','active_dynamic','active_intercept') else .15
                for seed in (range(10) if p=='random' else [0]): rows.extend(replay(g,prior,b,p,seed,v))
        for name,model in [('ridge',Ridge(alpha=1)),('bayesian_ridge',BayesianRidge())]:
            model.fit(design(train.a.to_numpy())[:,1:],train.y); pred=np.maximum(0,model.predict(design(g.a.to_numpy())[:,1:]));
            rows.extend(dict(id=sid,time=r.time,index=i,y=r.y,pred=pred[i],query=0,budget=0,method=name,seed=0,phase='evaluation' if i>=HORIZON else 'acquisition') for i,r in enumerate(g.itertuples()))
    return pd.DataFrame(rows)

def summarize(p,out):
    q=p[p.phase=='evaluation'].copy(); q['ae']=abs(q.y-q.pred); q['se']=(q.y-q.pred)**2
    s=q.groupby(['method','budget','seed','id']).agg(mae=('ae','mean'),mse=('se','mean')).reset_index(); s['rmse']=np.sqrt(s.mse); s=s.groupby(['method','budget','id'])[['mae','rmse']].mean().reset_index(); s.to_csv(out/'subject_metrics.csv',index=False)
    summary=s.groupby(['method','budget'])[['mae','rmse']].mean().reset_index(); summary.to_csv(out/'summary.csv',index=False)
    rng=np.random.default_rng(42); stats=[]
    for b in BUDGETS[1:]:
        a=s[(s.method=='active')&(s.budget==b)].set_index('id').mae
        for method in ('first','random','periodic','uncertainty','diversity','information'):
            z=(a-s[(s.method==method)&(s.budget==b)].set_index('id').mae).dropna().to_numpy(); boot=rng.choice(z,(5000,len(z)),replace=True).mean(axis=1); pv=wilcoxon(z).pvalue if np.any(z) else 1.; stats.append(dict(budget=b,comparator=method,delta_mae=z.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p=pv))
    st=pd.DataFrame(stats); order=np.argsort(st.p.to_numpy()); adj=np.empty(len(st)); adj[order]=np.minimum(1,np.maximum.accumulate(st.p.to_numpy()[order]*(len(st)-np.arange(len(st))))); st['p_holm']=adj; st.to_csv(out/'statistics.csv',index=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for name,g in summary.groupby('method'):
        if len(g)>1: plt.plot(g.budget,g.mae,marker='o',label=name)
    plt.xlabel('Reference budget (first 20 readings)'); plt.ylabel('Subject-macro MAE (mM)'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(out/'budget_curve.pdf'); plt.savefig(out/'budget_curve.png',dpi=300); plt.close()
    print(summary.to_string(index=False))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data/peerj.txt'); ap.add_argument('--output',default='results'); ap.add_argument('--quick',action='store_true'); args=ap.parse_args(); d=prepare(args.data); out=Path(args.output); out.mkdir(parents=True,exist_ok=True); print(len(d),'rows',d.id.nunique(),'subjects'); d.to_csv(out/'prepared.csv',index=False); p=experiment(d,args.quick); p.to_csv(out/'predictions.csv',index=False); summarize(p,out)
if __name__=='__main__': main()
