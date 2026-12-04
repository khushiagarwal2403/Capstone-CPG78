"""Pre-specified repeated independent simulations, paired conditional subject bootstrap."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
from hbki import compute_metrics
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--subjects',type=int,default=100);p.add_argument('--hours',type=float,default=2);p.add_argument('--stride',type=int,default=10);p.add_argument('--seeds',type=int,nargs='+',default=[20261129,20261130,20261201]);p.add_argument('--bootstrap',type=int,default=500);p.add_argument('--output',type=Path,default=ROOT/'results/v3/repeated_qmf');a=p.parse_args()
 if len(set(a.seeds))!=len(a.seeds) or a.bootstrap<1: p.error('Use unique seeds and positive bootstrap count')
 a.output.mkdir(parents=True,exist_ok=True); rows=[]; cis=[]
 for seed in a.seeds:
  folder=a.output/str(seed);data=folder/'data';res=folder/'fusion'
  subprocess.run([sys.executable,str(ROOT/'code/simulator.py'),'--n-subjects',str(a.subjects),'--duration-hours',str(a.hours),'--seed',str(seed),'--output-dir',str(data)],check=True)
  subprocess.run([sys.executable,str(ROOT/'code/paper_fusion.py'),'--data',str(data/'breath_simulation.npz'),'--output',str(res),'--seed',str(seed+1000),'--stride',str(a.stride),'--skip-robustness'],check=True)
  r=json.loads((res/'metrics.json').read_text())['metrics']
  for k,v in r.items():rows.append(dict(seed=seed,method=k,**{m:v[m] for m in ['r2','mae','rmse','ece','coverage_90','nll','crps','interval_width_90']}))
  with np.load(res/'predictions.npz') as d:
   y=d['beta_true'];ids=d['subject_id'];groups=[np.flatnonzero(ids==s) for s in np.unique(ids)];rng=np.random.default_rng(seed+2000);draws=[]
   for _ in range(a.bootstrap):
    ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]);m=[compute_metrics(y[ix],d[k+'_mean'][ix],d[k+'_std'][ix]) for k in ('CGF','QMF')];draws.append([m[1][k]-m[0][k] for k in ('r2','mae','ece')])
   for j,k in enumerate(('r2','mae','ece')):cis.append(dict(seed=seed,metric=k,delta=r['QMF'][k]-r['CGF'][k],low=np.nanpercentile(np.array(draws)[:,j],2.5),high=np.nanpercentile(np.array(draws)[:,j],97.5)))
 df=pd.DataFrame(rows);df.to_csv(a.output/'per_seed.csv',index=False);df.groupby('method').agg({k:['mean','std'] for k in ['r2','mae','rmse','ece','coverage_90','nll','crps','interval_width_90']}).to_csv(a.output/'summary.csv');pd.DataFrame(cis).to_csv(a.output/'paired_bootstrap.csv',index=False)
 print(df.to_string(index=False));print('Saved',a.output)
if __name__=='__main__':main()
