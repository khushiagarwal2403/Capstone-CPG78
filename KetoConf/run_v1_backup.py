import pathlib, argparse, json
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=pathlib.Path(__file__).resolve().parent

def prepare(path):
 d=pd.read_csv(path,sep=r'\s+',comment='#',names=['id','time','y','ace','a']); assert d.notna().all().all() and (d[['a','y']]>=0).all().all()
 return d.groupby(['id','time'],as_index=False)[['y','a']].mean().sort_values(['id','time']).reset_index(drop=True)

def features(d):
 out=[]
 for _,g in d.groupby('id',sort=False):
  a=np.log1p(g.a.to_numpy()); t=g.time.to_numpy()/3600
  for i,v in enumerate(a):
   h=a[max(np.searchsorted(t,t[i]-48),i-10):i]; gap=min(48,t[i]-t[i-1]) if i else 48
   if gap>24: h=np.array([])
   out.append([v,h.mean() if len(h) else v,h.std() if len(h) else 0,v-h[-1] if len(h) else 0,np.log1p(gap),len(h)])
 return np.array(out)

def base(kind):
 if kind=='ridge': return make_pipeline(StandardScaler(),Ridge(alpha=1))
 if kind=='bayes': return make_pipeline(StandardScaler(),BayesianRidge())
 if kind=='rf': return RandomForestRegressor(n_estimators=40,min_samples_leaf=8,random_state=42,n_jobs=1)
 return GradientBoostingRegressor(n_estimators=40,max_depth=2,min_samples_leaf=15,random_state=42)

def predict(m,x): return np.maximum(0,m.predict(x))

def harm_fit(x,y,ids,train):
 residual=np.zeros(len(train)); ti=ids[train]
 for k in np.unique(ti):
  v=ti==k; m=base('ridge').fit(x[train[~v],:1],y[train[~v]])
  residual[v]=y[train[v]]-predict(m,x[train[v],:1])
 return base('ridge').fit(x[train,:1],y[train]),base('gb').fit(x[train],residual),base('gb').fit(x[train],np.log(np.abs(residual)+.05))

def sacc(scores,groups,alpha=.1):
 k=len(np.unique(groups)); w=np.array([1/((k+1)*sum(groups==j)) for j in groups]); scores=np.r_[scores,np.inf]; w=np.r_[w,1/(k+1)]; order=np.argsort(scores)
 return scores[order[min(len(order)-1,np.searchsorted(np.cumsum(w[order]),1-alpha-1e-12))]]

def evaluate(d,noise=0,drift=0):
 x=features(d); y=d.y.to_numpy(); ids=d.id.to_numpy(); subjects=np.unique(ids); rows=[]
 for fold,s in enumerate(subjects):
  shuffled=np.random.default_rng(420+fold).permutation(subjects[subjects!=s]); cal=np.flatnonzero(np.isin(ids,shuffled[:10])); train=np.flatnonzero(np.isin(ids,shuffled[10:])); test=np.flatnonzero(ids==s)
  assert not (set(ids[cal])&set(ids[train]) or set(ids[test])&set(ids[train]) or set(ids[test])&set(ids[cal]))
  damaged=d.copy(); r=np.random.default_rng(42+fold); damaged.loc[test,'a']*=np.maximum(0,1+r.normal(0,noise,len(test))+drift*np.linspace(0,1,len(test)))
  xt=features(damaged)[test]; xc=x[cal]; b,c,sc=harm_fit(x,y,ids,train)
  def harm(z): return np.maximum(0,predict(b,z[:,:1])+c.predict(z))
  def sigma(z): return np.clip(np.exp(sc.predict(z)),.05,5)
  methods={}
  for name,kind,cols in [('Ridge','ridge',1),('Bayesian','bayes',1),('RF','rf',6),('GBDT','gb',6)]:
   m=base(kind).fit(x[train,:cols],y[train]); methods[name]=(predict(m,xc[:,:cols]),predict(m,xt[:,:cols]),np.ones(len(cal)),np.ones(len(test)),False)
  methods['HARM pooled']=(harm(xc),harm(xt),np.ones(len(cal)),np.ones(len(test)),False)
  methods['HARM scaled']=(harm(xc),harm(xt),sigma(xc),sigma(xt),False)
  methods['No HARM']=(predict(b,xc[:,:1]),predict(b,xt[:,:1]),np.ones(len(cal)),np.ones(len(test)),True)
  methods['KetoConf']=(harm(xc),harm(xt),sigma(xc),sigma(xt),True)
  for name,(pc,pt,scalec,scalet,balanced) in methods.items():
   scores=np.abs(y[cal]-pc)/scalec
   q=sacc(scores,ids[cal]) if balanced else np.sort(np.r_[scores,np.inf])[int(np.ceil((len(cal)+1)*.9))-1]
   lo=np.maximum(0,pt-q*scalet); hi=pt+q*scalet
   for j,p,l,u in zip(test,pt,lo,hi):
    decision=1 if l>=.5 else (0 if u<.5 else -1)
    rows.append((ids[j],d.time.iloc[j],y[j],name,p,l,u,decision))
 return pd.DataFrame(rows,columns=['id','time','y','method','pred','lo','hi','decision'])

def metrics(g):
 e=g.pred-g.y; covered=(g.y>=g.lo)&(g.y<=g.hi); accept=g.decision>=0; correct=g.decision==(g.y>=.5)
 return pd.Series(dict(n=len(g),mae=abs(e).mean(),rmse=np.sqrt((e**2).mean()),r2=r2_score(g.y,g.pred) if len(g)>1 and g.y.nunique()>1 else np.nan,coverage=covered.mean(),width=(g.hi-g.lo).mean(),accept=accept.mean(),selective_error=(~correct[accept]).mean() if accept.any() else np.nan,point_error=((g.pred>=.5)!=(g.y>=.5)).mean()))

def summarize(p): return pd.DataFrame({k:metrics(g) for k,g in p.groupby('method')}).T

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',default=ROOT/'data/peerj.txt');ap.add_argument('--output',default=ROOT/'results');args=ap.parse_args(); out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True)
 d=prepare(args.data); d.to_csv(out/'prepared.csv',index=False); p=evaluate(d); p.to_csv(out/'predictions.csv',index=False); s=summarize(p);s.to_csv(out/'metrics.csv'); print(s.to_string(),flush=True)
 per=pd.DataFrame([dict(id=i,method=m,**metrics(g)) for (i,m),g in p.groupby(['id','method'])]);per.to_csv(out/'per_subject.csv',index=False);per.groupby('method').mean(numeric_only=True).drop(columns='id').to_csv(out/'macro.csv')
 tests=[]; rng=np.random.default_rng(42)
 for comp in ['Ridge','HARM pooled','HARM scaled','No HARM']:
  for metric in ['mae','coverage','width']:
   v=per.pivot(index='id',columns='method',values=metric); delta=(v.KetoConf-v[comp]).to_numpy(); pv=wilcoxon(delta).pvalue if np.any(delta) else 1.; boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1); tests.append([comp,metric,delta.mean(),*np.quantile(boot,[.025,.975]),pv])
 st=pd.DataFrame(tests,columns=['comparison','metric','mean_difference','ci_low','ci_high','p']); order=np.argsort(st.p); adj=np.maximum.accumulate(st.p.to_numpy()[order]*(len(st)-np.arange(len(st)))); st['holm_p']=0.;st.loc[order,'holm_p']=np.minimum(1,adj);st.to_csv(out/'statistics.csv',index=False)
 rob=[]
 for n,b in [(0,0),(.1,0),(.2,0),(0,.2),(0,-.2)]:
  z=p if n==b==0 else evaluate(d,noise=n,drift=b); q=summarize(z).reset_index().rename(columns={'index':'method'});q['noise']=n;q['drift']=b;rob.append(q)
 rob=pd.concat(rob);rob.to_csv(out/'robustness.csv',index=False)
 plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 def save(name): plt.tight_layout();plt.savefig(out/(name+'.pdf'));plt.savefig(out/(name+'.png'),dpi=300);plt.close()
 fig,ax=plt.subplots(figsize=(6.6,3)); ax.bar(s.index,s.coverage);ax.axhline(.9,ls='--',color='black');ax.set_ylim(0,1.03);ax.set_ylabel('Empirical coverage');ax.tick_params(axis='x',rotation=35);save('coverage')
 fig,ax=plt.subplots(figsize=(5,3));ax.scatter(s.width,s.coverage);[ax.annotate(i,(r.width,r.coverage),fontsize=7) for i,r in s.iterrows()];ax.axhline(.9,ls='--',color='black');ax.set(xlabel='Mean interval width (mM)',ylabel='Coverage');save('efficiency')
 g=p[p.method=='KetoConf'];fig,ax=plt.subplots(figsize=(4,3));ax.scatter(g.y,g.pred,s=7,alpha=.4);ax.plot([0,6],[0,6],ls='--',color='black');ax.set(xlabel='Measured BHB (mM)',ylabel='Predicted BHB (mM)');save('predicted')
 fig,ax=plt.subplots(figsize=(5,3)); widths=g.hi-g.lo; rates=[]
 for f in np.linspace(.1,1,10):
  sub=g.loc[widths.nsmallest(int(f*len(g))).index];rates.append(((sub.pred>=.5)!=(sub.y>=.5)).mean())
 ax.plot(np.linspace(.1,1,10),rates,marker='o',label='Width-ranked point decisions');ax.scatter([s.loc['KetoConf','accept']],[s.loc['KetoConf','selective_error']],marker='x',label='SKI');ax.set(xlabel='Acceptance fraction',ylabel='Classification error');ax.legend(fontsize=7);save('selective')
 fig,ax=plt.subplots(figsize=(5,3));r=rob[rob.method=='KetoConf'];ax.bar(['Clean','Noise 10%','Noise 20%','Drift +20%','Drift -20%'],r.coverage);ax.axhline(.9,ls='--',color='black');ax.set_ylabel('Coverage');ax.tick_params(axis='x',rotation=25);save('robustness')
 (out/'config.json').write_text(json.dumps(dict(n=len(d),subjects=len(d.id.unique()),alpha=.1,threshold=.5,calibration_subjects=10,training_subjects=8,seed=42),indent=2))
if __name__=='__main__': main()
