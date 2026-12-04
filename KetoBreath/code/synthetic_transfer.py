"""Exploratory synthetic-to-real transfer using only compatible acetone ppm.
Synthetic clean acetone approximates end-tidal measurements, not verified
compatible with PeerJ device. Transfer a fitted source regression mean as
prior mean, fit residual Bayesian Ridge on real training subjects only.
No missing real gases or quality features are fabricated.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp
from scipy.spatial.distance import cdist,pdist
from utils import load_peerj_dataset
from novel_transfer_learning import metrics,mixture
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--synthetic',type=Path,default=ROOT/'data/v2/breath_simulation.npz');p.add_argument('--real',type=Path,default=ROOT/'data/peerj-08-9969-s006.txt');p.add_argument('--output',type=Path,default=ROOT/'results/v3/transfer');a=p.parse_args()
 from train import split_subjects,json_safe
 with np.load(a.synthetic,allow_pickle=False) as d:
  ids=split_subjects(d,20261128)['uaft_train'];mask=np.isin(d['subject_id'],ids);sx=d['acetone_clean_ppm'][mask][::30,None];sy=d['betaHB_mM'][mask][::30]
 scaler=StandardScaler().fit(sx); source=BayesianRidge().fit(scaler.transform(sx),sy)
 real=load_peerj_dataset(a.real); X=real['breath_ppm'][:,None];y=real['blood_mM'];ids=real['user_id'];sp,ss=source.predict(scaler.transform(X),return_std=True)
 pred={k:np.empty((len(y),2)) for k in ['synthetic_only','real_only','adapted','real_ugtl','transfer_ugtl']};pred['synthetic_only'][:]=np.column_stack((sp,ss))
 for sid in np.unique(ids):
  tr=ids!=sid;te=~tr;sc=StandardScaler().fit(X[tr]);A=sc.transform(X[tr]);B=sc.transform(X[te]);d=pdist(A);h=max(np.median(d[d>1e-8]) if np.any(d>1e-8) else 1.,1e-6)
  for name,prior in [('real_only',False),('adapted',True)]:
   m=BayesianRidge().fit(A,y[tr]-(sp[tr] if prior else 0));mu,sd=m.predict(B,return_std=True);pred[name][te]=np.column_stack((mu+(sp[te] if prior else 0),sd))
  for name,prior in [('real_ugtl',False),('transfer_ugtl',True)]:
   means=[];stds=[];logs=[]
   for s in np.unique(ids[tr]):
    sel=ids[tr]==s; m=BayesianRidge().fit(A[sel],y[tr][sel]-(sp[tr][sel] if prior else 0));mu,sd=m.predict(B,return_std=True);means.append(mu+(sp[te] if prior else 0));stds.append(np.maximum(sd,1e-6));logs.append(logsumexp(-cdist(B,A[sel],'sqeuclidean')/(2*h*h),axis=1)-np.log(sel.sum()))
   M,S,L=map(np.column_stack,(means,stds,logs));pred[name][te]=np.column_stack(mixture(M,S,L-np.log(S)))
 a.output.mkdir(parents=True,exist_ok=True)
 # Descriptive domain gap only; never use held-out real labels to tune source.
 quantiles=[0,.05,.25,.5,.75,.95,1]
 pd.DataFrame({'quantile':quantiles,'synthetic_clean_acetone_ppm':np.quantile(sx,quantiles),'real_acetone_ppm':np.quantile(X,quantiles)}).to_csv(a.output/'domain_gap_acetone.csv',index=False)
 results={k:metrics(y,v) for k,v in pred.items()};pd.DataFrame(results).T.to_csv(a.output/'metrics.csv');(a.output/'metrics.json').write_text(json.dumps(json_safe(results),indent=2));np.savez_compressed(a.output/'predictions.npz',blood_true=y,subject_id=ids,**{k:v for k,v in pred.items()});print(pd.DataFrame(results).T)
if __name__=='__main__':main()
