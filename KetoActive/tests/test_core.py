import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import *
d=prepare(Path(__file__).resolve().parents[1]/'data/peerj.txt'); assert len(d)==1212 and d.id.nunique()==19
sid=d.id.iloc[0]; g=d[d.id==sid].copy(); p=fit(d[d.id!=sid]); assert np.linalg.eigvalsh(p[1]).min()>0 and p[2]>0
for mode in MODES:
 for pol in POLICIES:
  for w in (10,20,0):
   a=pd.DataFrame(replay(g,p,3,mode,pol,w),columns=COLS); assert a['query'].sum()<=3 and np.isfinite(a.pred).all()
   if w: assert a.loc[a['index']>=w,'query'].sum()==0
   # Alter all unqueried labels: predictions and acquisition must be unchanged.
   changed=g.copy(); changed.loc[a['query'].to_numpy()==0,'y']+=99
   b=pd.DataFrame(replay(changed,p,3,mode,pol,w),columns=COLS); assert np.array_equal(a.pred,b.pred) and np.array_equal(a['query'],b['query'])
   # Current queried label cannot affect its own prediction.
   if not a["query"].any(): continue
   i=np.flatnonzero(a['query'])[0]; changed=g.copy(); changed.iloc[i,changed.columns.get_loc('y')]+=99
   b=pd.DataFrame(replay(changed,p,3,mode,pol,w),columns=COLS); assert np.array_equal(a.pred.iloc[:i+1],b.pred.iloc[:i+1])
print('All core budget, finite-prediction and label-access tests passed.')
# Streaming decisions and predictions cannot depend on eventual trajectory length.
for mode in MODES:
 for pol in POLICIES:
  a=pd.DataFrame(replay(g,p,3,mode,pol,0),columns=COLS)
  b=pd.DataFrame(replay(g.iloc[:15],p,3,mode,pol,0),columns=COLS)
  assert np.array_equal(a.pred.iloc[:15],b.pred) and np.array_equal(a['query'].iloc[:15],b['query'])
print('Streaming prefix invariance passed.')
