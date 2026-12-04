import numpy as np
import pandas as pd
from run import prepare,features,sacc,ROOT

d=prepare(ROOT/'data/peerj.txt'); assert len(d)==1212 and d.id.nunique()==19
x=features(d); assert np.isfinite(x).all()
changed=d.copy(); changed.loc[1:,'y']=999; assert np.array_equal(x,features(changed))
changed=d.copy(); changed.loc[1:,'a']=999; assert np.array_equal(x[0],features(changed)[0])
assert np.isinf(sacc(np.array([1.,2.]),np.array([1,2])))
assert sacc(np.arange(10.),np.arange(10))==9
p=pd.read_csv(ROOT/'results/predictions.csv'); assert len(p)==1212*8 and p.groupby('method').id.nunique().eq(19).all()
assert (p.lo<=p.pred).all() and (p.hi>=p.pred).all()
assert ((p.decision==1)==(p.lo>=.5)).all(); assert ((p.decision==0)==(p.hi<.5)).all()
print('All basic tests passed.')
