"""Generate measured direct fusion comparison and robustness figures."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'results/v3/paper_fusion');a=p.parse_args();r=json.loads((a.results/'metrics.json').read_text());out=a.results/'figures';out.mkdir(exist_ok=True)
 def save(fig,name):
  fig.tight_layout();fig.savefig(out/(name+'.pdf'));fig.savefig(out/(name+'.png'),dpi=300);plt.close(fig)
 with np.load(a.results/'predictions.npz',allow_pickle=False) as d:
  y=d['beta_true']>.5
  for k in ['CGF','QMF']:
   cm=confusion_matrix(y,d[k+'_mean']>=r['metrics'][k]['threshold'],labels=[0,1]);assert np.array_equal(cm,r['metrics'][k]['confusion_matrix']);disp=ConfusionMatrixDisplay(cm);disp.plot();save(disp.figure_,k+'_confusion')
  v=np.abs(d['shap_values']).mean(0);fig,ax=plt.subplots();ix=np.argsort(v);ax.barh(d['shap_feature_names'][ix],v[ix]);ax.set_xlabel('Mean absolute attribution (gated representation)');save(fig,'QMF_shap')
 for kind in ['noise','drift']:
  fig,ax=plt.subplots();found=False
  for k in ['CGF','QMF']:
   rows=[x for x in r['robustness'] if x['kind']==kind and x['method']==k]
   if rows: ax.plot([x['level'] for x in rows],[x['auc'] for x in rows],marker='o',label=k);found=True
  if found: ax.set(xlabel='Perturbation (training SD)',ylabel='ROC AUC',ylim=(0,1));ax.legend();save(fig,kind+'_comparison')
  else: plt.close(fig)
if __name__=='__main__':main()
