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


def fit_harm_point(x, y, ids, train):

    train = np.asarray(train)
    ti = ids[train]

    residual = np.zeros(len(train))

    for k in np.unique(ti):

        v = ti == k

        inner_train = train[~v]
        inner_valid = train[v]

        m = base('ridge').fit(
            x[inner_train, :1],
            y[inner_train]
        )

        residual[v] = (
            y[inner_valid]
            - predict(m, x[inner_valid, :1])
        )

    b = base('ridge').fit(
        x[train, :1],
        y[train]
    )

    c = base('gb').fit(
        x[train],
        residual
    )

    return b, c


def harm_fit(x, y, ids, train):

    train = np.asarray(train)
    ti = ids[train]

    final_residual = np.zeros(len(train))

    # Cross-fit the complete corrected predictor.
    for k in np.unique(ti):

        v = ti == k

        inner_train = train[~v]
        inner_valid = train[v]

        b_inner, c_inner = fit_harm_point(
            x, y, ids, inner_train
        )

        mu_inner = np.maximum(
            0,
            predict(
                b_inner,
                x[inner_valid, :1]
            )
            + c_inner.predict(
                x[inner_valid]
            )
        )

        final_residual[v] = (
            y[inner_valid] - mu_inner
        )

    assert np.isfinite(final_residual).all()

    # Fit final point estimator.
    b, c = fit_harm_point(
        x, y, ids, train
    )

    # Learn scale from corrected-model errors.
    sc = base('gb').fit(
        x[train],
        np.log(
            np.abs(final_residual) + .05
        )
    )

    return b, c, sc


def sacc(scores,groups,alpha=.1):
 k=len(np.unique(groups)); w=np.array([1/((k+1)*sum(groups==j)) for j in groups]); scores=np.r_[scores,np.inf]; w=np.r_[w,1/(k+1)]; order=np.argsort(scores)
 return scores[order[min(len(order)-1,np.searchsorted(np.cumsum(w[order]),1-alpha-1e-12))]]


def balanced_empirical(scores, groups, alpha=.1):

    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)

    subjects = np.unique(groups)

    weights = np.zeros(len(scores))

    for s in subjects:

        mask = groups == s

        weights[mask] = (
            1 / (len(subjects) * mask.sum())
        )

    order = np.argsort(scores)

    cumulative = np.cumsum(weights[order])

    index = np.searchsorted(
        cumulative, 1-alpha-1e-12
    )

    index = min(index, len(scores)-1)

    return scores[order[index]]


def subject_max_conformal(scores, groups, alpha=.1):

    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)

    maxima = np.array([
        scores[groups == s].max()
        for s in np.unique(groups)
    ])

    k = int(np.ceil(
        (len(maxima)+1)*(1-alpha)-1e-12
    ))

    if k > len(maxima):
        return np.inf

    return np.sort(maxima)[k-1]


def calibration_quantile(scores, groups, method, alpha=.1):

    if method == "sacc":
        return sacc(scores, groups, alpha)

    if method == "balanced":
        return balanced_empirical(
            scores, groups, alpha
        )

    if method == "subject_max":
        return subject_max_conformal(
            scores, groups, alpha
        )

    if method == "pooled":

        ordered = np.sort(
            np.r_[scores, np.inf]
        )

        k = int(np.ceil(
            (len(scores)+1)*(1-alpha)-1e-12
        ))

        return ordered[k-1]

    raise ValueError(method)



def missing_history_features(d, test, rate, seed):

    rng = np.random.default_rng(seed)

    g = d.iloc[test].copy()

    keep = rng.random(len(g)) >= rate

    output = []

    for i in range(len(g)):

        previous = np.flatnonzero(keep[:i])

        selected = np.r_[previous, i]

        subset = g.iloc[selected]

        output.append(features(subset)[-1])

    return np.asarray(output)


def evaluate(d,noise=0,drift=0,split_seed=420,noise_seed=42,missing_rate=0):
 x=features(d); y=d.y.to_numpy(); ids=d.id.to_numpy(); subjects=np.unique(ids); rows=[]
 for fold,s in enumerate(subjects):
  shuffled=np.random.default_rng(split_seed+fold).permutation(subjects[subjects!=s]); cal=np.flatnonzero(np.isin(ids,shuffled[:10])); train=np.flatnonzero(np.isin(ids,shuffled[10:])); test=np.flatnonzero(ids==s)
  assert not (set(ids[cal])&set(ids[train]) or set(ids[test])&set(ids[train]) or set(ids[test])&set(ids[cal]))
  damaged=d.copy(); r=np.random.default_rng(noise_seed+fold); damaged.loc[test,'a']*=np.maximum(0,1+r.normal(0,noise,len(test))+drift*np.linspace(0,1,len(test)))
  xt=missing_history_features(damaged,test,missing_rate,noise_seed+fold) if missing_rate>0 else features(damaged)[test]; xc=x[cal]; b,c,sc=harm_fit(x,y,ids,train)
  def harm(z): return np.maximum(0,predict(b,z[:,:1])+c.predict(z))
  def sigma(z): return np.clip(np.exp(sc.predict(z)),.05,5)
  methods={}
  for name,kind,cols in [('Ridge','ridge',1),('Bayesian','bayes',1),('RF','rf',6),('GBDT','gb',6)]:
   m=base(kind).fit(x[train,:cols],y[train]); methods[name]=(predict(m,xc[:,:cols]),predict(m,xt[:,:cols]),np.ones(len(cal)),np.ones(len(test)),False)
  for name,kind,cols in [('History Ridge','ridge',6),('History Bayesian','bayes',6),('Static RF','rf',1),('Static GBDT','gb',1)]:
   m=base(kind).fit(x[train,:cols],y[train])
   methods[name]=(predict(m,xc[:,:cols]),predict(m,xt[:,:cols]),np.ones(len(cal)),np.ones(len(test)),False)
  methods['HARM pooled']=(harm(xc),harm(xt),np.ones(len(cal)),np.ones(len(test)),False)
  methods['HARM scaled']=(harm(xc),harm(xt),sigma(xc),sigma(xt),False)
  methods['No HARM']=(predict(b,xc[:,:1]),predict(b,xt[:,:1]),np.ones(len(cal)),np.ones(len(test)),True)
  methods['KetoConf']=(harm(xc),harm(xt),sigma(xc),sigma(xt),True)
  methods['HARM balanced']=(harm(xc),harm(xt),sigma(xc),sigma(xt),'balanced')
  methods['HARM subject-max']=(harm(xc),harm(xt),sigma(xc),sigma(xt),'subject_max')
  methods['HARM SACC unit']=(harm(xc),harm(xt),np.ones(len(cal)),np.ones(len(test)),'sacc')
  methods['HARM balanced unit']=(harm(xc),harm(xt),np.ones(len(cal)),np.ones(len(test)),'balanced')
  # Cross-fitted Ridge residual scale.
  ridge_residual = np.zeros(len(train))
  train_ids = ids[train]

  for subject in np.unique(train_ids):
      mask = train_ids == subject

      inner = base('ridge').fit(
          x[train[~mask], :1],
          y[train[~mask]]
      )

      ridge_residual[mask] = (
          y[train[mask]]
          - predict(inner, x[train[mask], :1])
      )

  ridge_scale_model = base('gb').fit(
      x[train],
      np.log(np.abs(ridge_residual) + .05)
  )

  rc = predict(b, xc[:, :1])
  rt = predict(b, xt[:, :1])

  rsc = np.clip(
      np.exp(ridge_scale_model.predict(xc)),
      .05, 5
  )

  rst = np.clip(
      np.exp(ridge_scale_model.predict(xt)),
      .05, 5
  )

  uc = np.ones(len(cal))
  ut = np.ones(len(test))

  methods['Ridge balanced unit'] = (
      rc, rt, uc, ut, 'balanced'
  )

  methods['Ridge subject-max unit'] = (
      rc, rt, uc, ut, 'subject_max'
  )

  methods['Ridge scaled pooled'] = (
      rc, rt, rsc, rst, 'pooled'
  )

  methods['Ridge scaled balanced'] = (
      rc, rt, rsc, rst, 'balanced'
  )

  methods['Ridge scaled SACC'] = (
      rc, rt, rsc, rst, 'sacc'
  )

  methods['Ridge scaled subject-max'] = (
      rc, rt, rsc, rst, 'subject_max'
  )

  methods['HARM subject-max unit'] = (
      harm(xc), harm(xt),
      uc, ut, 'subject_max'
  )
  for name,(pc,pt,scalec,scalet,balanced) in methods.items():
   scores=np.abs(y[cal]-pc)/scalec
   mode=balanced if isinstance(balanced,str) else ('sacc' if balanced else 'pooled')
   q=calibration_quantile(scores,ids[cal],mode,alpha=.1)
   lo=np.maximum(0,pt-q*scalet); hi=pt+q*scalet
   for j,p,l,u in zip(test,pt,lo,hi):
    decision=1 if l>=.5 else (0 if u<.5 else -1)
    rows.append((ids[j],d.time.iloc[j],y[j],name,p,l,u,decision))
 return pd.DataFrame(rows,columns=['id','time','y','method','pred','lo','hi','decision'])


def metrics(g, alpha=.1):

    y = g.y.to_numpy()
    pred = g.pred.to_numpy()
    lo = g.lo.to_numpy()
    hi = g.hi.to_numpy()
    decision = g.decision.to_numpy()

    e = pred - y

    covered = (y >= lo) & (y <= hi)

    accept = decision >= 0

    true_class = (y >= .5).astype(int)

    correct = decision == true_class

    width = hi - lo

    interval_score = (
        width
        + (2 / alpha) * np.maximum(lo - y, 0)
        + (2 / alpha) * np.maximum(y - hi, 0)
    )

    coverage = covered.mean()

    return pd.Series(dict(

        n=len(g),

        mae=np.abs(e).mean(),

        rmse=np.sqrt((e**2).mean()),

        r2=r2_score(y, pred)
        if len(g)>1 and np.unique(y).size>1
        else np.nan,

        coverage=coverage,

        coverage_error=abs(
            coverage - (1-alpha)
        ),

        coverage_gap=coverage - (1-alpha),

        width=width.mean(),

        median_width=np.median(width),

        interval_score=interval_score.mean(),

        accept=accept.mean(),

        abstention=1-accept.mean(),

        accepted_count=int(accept.sum()),

        accepted_errors=int(
            (accept & ~correct).sum()
        ),

        selective_error=(
            (~correct[accept]).mean()
            if accept.any()
            else np.nan
        ),

        false_definitive_rate=(
            accept & ~correct
        ).mean(),

        point_error=(
            (pred >= .5) != (y >= .5)
        ).mean(),

        lower_miss_rate=(y < lo).mean(),

        upper_miss_rate=(y > hi).mean(),

        finite_interval_rate=(
            np.isfinite(lo) & np.isfinite(hi)
        ).mean()

    ))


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
