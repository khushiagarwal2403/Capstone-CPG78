"""KetoActive V2: retrospective research, not clinical use."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from v1_reference import prepare
BUDGETS=(0,1,3,5,10)
MODES=('intercept','full','adaptive')
POLICIES=('first','random','periodic','uncertainty','diversity','information','active')

def design(a): return np.column_stack((np.ones(len(a)),np.log1p(a)-1))

def fit(d):
    # Gaussian random coefficients, marginal likelihood EM, source subjects only.
    groups=[(design(g.a.to_numpy()),g.y.to_numpy()) for _,g in d.groupby('id')]
    X=np.concatenate([x for x,y in groups]); Y=np.concatenate([y for x,y in groups])
    m=np.linalg.lstsq(X,Y,rcond=None)[0]; P=np.eye(2)*.1; R=.15
    suff=[(x.T@x,x.T@y,y@y,len(y)) for x,y in groups]
    for _ in range(50):
        inv=np.linalg.inv(P); posts=[]; err=0
        for xx,xy,yy,n in suff:
            C=np.linalg.inv(inv+xx/R); u=C@(inv@m+xy/R); posts.append((u,C)); err+=yy-2*u@xy+u@xx@u+np.trace(xx@C)
        m=np.mean([u for u,C in posts],axis=0); P=np.mean([C+np.outer(u-m,u-m) for u,C in posts],axis=0)+np.eye(2)*1e-7; R=max(err/len(Y),1e-5)
    M=np.mean([x.T@x/len(x) for x,y in groups],axis=0)
    return m,P,R,M

def replay(g,prior,budget,mode,policy,window=20,seed=0,threshold=.15,gate=.25,process=0.,scenario='clean',save=True):
    m,P,R,M=prior; m=m.copy(); P=P.copy(); init=P.copy(); mi=m.copy(); Pi=np.diag([P[0,0],0.]); x=design(g.a.to_numpy()); y=g.y.to_numpy(); t=g.time.to_numpy(); sid=g.id.iloc[0]; rng=np.random.default_rng(seed); perturb=np.random.default_rng(912+seed); n=len(y)
    if scenario=='noise': x=design(np.maximum(0,g.a.to_numpy()*(1+perturb.normal(0,.15,n))))
    if scenario=='drift': x=design(g.a.to_numpy()*np.linspace(1,1.25,n))
    if scenario=='missing':
        for i in np.flatnonzero(perturb.random(n)<.15): x[i]=x[i-1] if i else [1.,0.]
    deadline=window or n; k=0; queried=[]; observed=[]; pending=[]; rows=[]; errors=[]
    periodic=set(np.floor(np.arange(budget)*deadline/max(budget,1)).astype(int))
    def update(h,yy):
        observed.append(h[1])
        for u,C in ((m,P),(mi,Pi)):
            v=C@h; den=R+h@v; u+=v/den*(yy-h@u); C-=np.outer(v,v)/den; C[:]=(C+C.T)/2
    for i,h in enumerate(x):
        if i and process:
            dt=min(max((t[i]-t[i-1])/3600,0),48); P+=np.eye(2)*process*dt; Pi[0,0]+=process*dt
        for due,hh,yy in pending[:]:
            if due==i: update(hh,yy)
        reduction=1-P[1,1]/init[1,1]; full=mode=='full' or (mode=='adaptive' and len(observed)>=2 and np.ptp(observed)>=.35 and reduction>=gate)
        u,C=(m,P) if full else (mi,Pi); pred=max(0.,float(h@u)); v=float(h@C@h); remaining=budget-k; slots=deadline-i; q=False
        if remaining>0 and slots>0:
            if slots<=remaining: q=True
            elif policy=='first': q=True
            elif policy=='random': q=rng.random()<remaining/slots
            elif policy=='periodic': q=i in periodic
            elif policy=='uncertainty': q=v/R>threshold
            elif policy=='diversity': q=not queried or min(abs(h[1]-z) for z in queried)>threshold
            else:
                rel=float(h@C@M@C@h/(R+v))/max(float(np.trace(M@C)),1e-12)
                if policy=='active':
                    vf=float(h@P@h); gf=float(h@P@M@P@h/(R+vf))/max(float(np.trace(M@P)),1e-12)
                    rel=(.5*rel+.5*gf) if mode=='adaptive' else rel
                    q=rel>threshold*(1-remaining/slots)
                else: q=rel>threshold
        evaluation=not window or i>=window
        if save: rows.append((sid,t[i],i,y[i],pred,int(q),budget,mode,policy,seed,window,scenario,int(full),'evaluation' if evaluation else 'acquisition',process))
        if evaluation: errors.append(abs(y[i]-pred))
        if q:
            queried.append(h[1]); k+=1; yy=y[i]+(perturb.normal(0,.1) if scenario=='reference_noise' else 0)
            if scenario=='delay': pending.append((i+2,h.copy(),yy))
            else: update(h,yy)
    assert k==budget
    return rows if save else np.mean(errors)

COLS=['id','time','index','y','pred','query','budget','mode','policy','seed','window','scenario','full_enabled','phase','process']

def tune(inner,b,mode,policy,window,quick,dynamic=False):
    thresholds=[.15] if quick or policy in ('first','random','periodic') else [.1,.3]
    gates=[.15,.4] if mode=='adaptive' and not quick else [.25]
    processes=[0.,.0001,.001] if dynamic and not quick else [0.]
    opts=[(a,g,z) for a in thresholds for g in gates for z in processes]
    if len(opts)==1:return opts[0]
    # Random policy uses matched seeds for tuning and evaluation; inner subjects only.
    return min(opts,key=lambda z:np.mean([replay(g,p,b,mode,policy,window,seed=s,threshold=z[0],gate=z[1],process=z[2],save=False) for g,p in inner for s in (range(5) if policy=='random' else [0])]))

def experiment(d,quick=False,extended=False):
    rows=[]; configs=[]; groups=list(d.groupby('id')); windows=[20,10,0] if extended else [20]
    for sid,g in groups:
        tr=d[d.id!=sid]; p=fit(tr); inner=[] if quick else [(gg,fit(tr[tr.id!=ss])) for ss,gg in tr.groupby('id')]; print('LOSO',sid,flush=True)
        for w in windows:
            rows+=replay(g,p,0,'intercept','first',w)
            for b in BUDGETS[1:]:
                for mode in MODES:
                    for policy in POLICIES:
                        th,gate,proc=tune(inner,b,mode,policy,w,quick)
                        configs.append((sid,w,b,mode,policy,th,gate,proc,'clean'))
                        for seed in (range(5) if policy=='random' else [0]):rows+=replay(g,p,b,mode,policy,w,seed,th,gate,proc)
                        if extended and w==20 and b in (3,5) and policy in ('first','active'):
                            for sc in ('noise','drift','missing','delay','reference_noise'):rows+=replay(g,p,b,mode,policy,w,0,th,gate,proc,sc)
                        if extended and not quick and w==20 and policy in ('first','active'):
                            th2,ga2,pr2=tune(inner,b,mode,policy,w,quick,True)
                            rows+=replay(g,p,b,mode,policy,w,0,th2,ga2,pr2,'dynamic'); configs.append((sid,w,b,mode,policy,th2,ga2,pr2,'dynamic'))
    return pd.DataFrame(rows,columns=COLS),pd.DataFrame(configs,columns=['id','window','budget','mode','policy','threshold','gate','process','scenario'])

def summarize(p,out):
    q=p[p.phase=='evaluation'].copy(); q['ae']=abs(q.y-q.pred); q['se']=(q.y-q.pred)**2; q['correct']=(q.y>=.5)==(q.pred>=.5)
    keys=['window','scenario','mode','policy','budget']; s=q.groupby(keys+['id','seed']).agg(mae=('ae','mean'),mse=('se','mean'),accuracy=('correct','mean')).reset_index(); s['rmse']=np.sqrt(s.pop('mse')); s=s.groupby(keys+['id'])[['mae','rmse','accuracy']].mean().reset_index(); s.to_csv(out/'subject_metrics.csv',index=False); sm=s.groupby(keys)[['mae','rmse','accuracy']].mean().reset_index(); sm.to_csv(out/'summary.csv',index=False)
    clean=s[(s.window==20)&(s.scenario=='clean')]; rng=np.random.default_rng(42); stats=[]
    for b in BUDGETS[1:]:
        a=clean[(clean.budget==b)&(clean['mode']=='adaptive')&(clean.policy=='active')].set_index('id').mae
        for mode in MODES:
            for pol in POLICIES:
                if (mode,pol)==('adaptive','active'):continue
                other=clean[(clean.budget==b)&(clean['mode']==mode)&(clean.policy==pol)].set_index('id').mae; z=(a-other).dropna().to_numpy(); boot=rng.choice(z,(5000,len(z)),replace=True).mean(axis=1); stats.append((b,mode,pol,z.mean(),*np.quantile(boot,[.025,.975]),wilcoxon(z).pvalue if np.any(z) else 1.))
    st=pd.DataFrame(stats,columns=['budget','mode','policy','delta_mae','lo','hi','p']); ix=np.argsort(st.p); adj=np.empty(len(st)); adj[ix]=np.minimum(1,np.maximum.accumulate(st.p.to_numpy()[ix]*(len(st)-np.arange(len(st))))); st['p_holm']=adj; st.to_csv(out/'statistics.csv',index=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5)); z=sm[(sm.window==20)&(sm.scenario=='clean')]; base=z[z.budget==0].mae.iloc[0]; ax.axhline(base,ls='--',color='black',label='Population')
    for (mode,policy),g in z[z.budget>0].groupby(['mode','policy']):
        if policy in ('active','first','periodic'):ax.plot(g.budget,g.mae,marker='o',label=f'{mode}/{policy}')
    ax.set(xlabel='Blood reference budget',ylabel='Subject-macro MAE (mM)'); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(out/'budget_curve.png',dpi=300); fig.savefig(out/'budget_curve.pdf'); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data/peerj.txt'); ap.add_argument('--output',default='results'); ap.add_argument('--quick',action='store_true'); ap.add_argument('--extended',action='store_true'); a=ap.parse_args(); d=prepare(a.data); assert d.groupby('id').size().min()>20; out=Path(a.output); out.mkdir(parents=True,exist_ok=True); d.to_csv(out/'prepared.csv',index=False); p,c=experiment(d,a.quick,a.extended); p.to_csv(out/'predictions.csv',index=False); c.to_csv(out/'tuning.csv',index=False); summarize(p,out); print('DONE',len(p),'predictions')
if __name__=='__main__':main()
