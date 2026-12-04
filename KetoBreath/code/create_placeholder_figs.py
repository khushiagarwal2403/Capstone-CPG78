"""Generate evidence-based figures from corrected train.py and UGTL outputs.
No training, threshold tuning, fabricated predictions or placeholder metrics.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from utils import calibration_curve, plot_ablation

ROOT = Path(__file__).resolve().parents[1]

def save(fig, out, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

def vector(a, n=None):
    a = np.asarray(a, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or (n is not None and len(a)!=n):
        raise ValueError('Invalid or misaligned prediction vector')
    return a

def matrix_plot(cm, out, name, title):
    cm = np.asarray(cm)
    if cm.shape != (2,2) or not np.isfinite(cm).all() or np.any(cm<0) or np.any(cm!=cm.astype(int)):
        raise ValueError('Invalid confusion matrix')
    fig, ax = plt.subplots(figsize=(5,4.5))
    ConfusionMatrixDisplay(cm.astype(int), display_labels=['Non-ketosis','Ketosis']).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    save(fig,out,name)

def calibration_plot(y, series, out, name):
    fig,ax=plt.subplots(figsize=(5.5,5))
    ax.plot([0,1],[0,1],'k--',label='Ideal')
    for label, mean, std in series:
        mean=vector(mean,len(y)); std=vector(std,len(y))
        if np.any(std<0): raise ValueError('Negative uncertainty')
        levels, observed=calibration_curve(y,mean,std)
        ax.plot(levels,observed,marker='o',label=label)
    ax.set(xlabel='Nominal coverage',ylabel='Empirical coverage',xlim=(0,1),ylim=(0,1))
    ax.legend(); save(fig,out,name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results/v3')
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args(); src=args.results; out=args.output or src/'figures'
    out.mkdir(parents=True,exist_ok=True)
    # Only overwrite generated files; remove stale versions for skipped optional plots.
    names=['hbki_confusion_matrix','fixed_weights_confusion_matrix','noise_robustness_synthetic','drift_robustness_synthetic','h2_prediction','calibration_curve','shap_summary_synthetic','real_calibration','ablation']
    for name in names:
        for ext in ('png','pdf'):
            (out/f'{name}.{ext}').unlink(missing_ok=True)
    report=json.loads((src/'metrics.json').read_text())
    with np.load(src/'test_predictions.npz',allow_pickle=False) as d:
        y=vector(d['beta_true']); mean=vector(d['beta_mean'],len(y)); std=vector(d['beta_std'],len(y))
        threshold=float(d['threshold']); labels=(y>0.5).astype(int)
        if not np.isfinite(threshold) or len(np.unique(labels))!=2: raise ValueError('Invalid threshold or single-class test data')
        cm=confusion_matrix(labels,mean>=threshold,labels=[0,1])
        if not np.array_equal(cm,report['hbki']['confusion_matrix']): raise ValueError('Prediction and report confusion matrices disagree')
        if not np.isclose(roc_auc_score(labels,mean),report['hbki']['auc']): raise ValueError('Prediction and report AUC disagree')
        matrix_plot(cm,out,'hbki_confusion_matrix','Full UAFT + HBKI')
        baseline=report.get('ablation',{}).get('Fixed weights',{}).get('confusion_matrix')
        if baseline is not None:
            if not np.array_equal(np.asarray(baseline).sum(axis=1),cm.sum(axis=1)): raise ValueError('Baseline test class counts disagree')
            matrix_plot(baseline,out,'fixed_weights_confusion_matrix','Fixed-weight Bayesian baseline')
        else: print('Skipped baseline confusion matrix: no saved counts')
        calibration_plot(y,[('Full UAFT + HBKI',mean,std)],out,'calibration_curve')
        # Gas order is defined by corrected train.py: acetone, ammonia, methane, H2, H2S.
        gt,gm=np.asarray(d['gas_true']),np.asarray(d['gas_mean'])
        if gt.shape!=(len(y),5) or gm.shape!=gt.shape: raise ValueError('Invalid gas prediction dimensions')
        a,b=vector(gt[:,3]),vector(gm[:,3],len(y))
        fig,ax=plt.subplots(figsize=(5.5,5)); ax.scatter(a,b,s=8,alpha=.35)
        lo=min(a.min(),b.min()); hi=max(a.max(),b.max()); ax.plot([lo,hi],[lo,hi],'k--',label='Ideal')
        ax.set(xlabel='Observed hydrogen (ppm)',ylabel='Predicted hydrogen (ppm)',title='Synthetic held-out gas predictions'); ax.legend(); save(fig,out,'h2_prediction')
        shap=np.asarray(d['shap_values']); features=np.asarray(d['shap_feature_names']).astype(str)
        if shap.shape!=(len(y),len(features)) or not len(features) or not np.isfinite(shap).all(): raise ValueError('Invalid SHAP arrays')
        importance=np.abs(shap).mean(axis=0); order=np.argsort(importance)
        fig,ax=plt.subplots(figsize=(7,max(3,0.35*len(features)+1)))
        ax.barh(features[order],importance[order]); ax.set_xlabel('Mean absolute linear SHAP attribution (mM)'); ax.set_title('Synthetic held-out HBKI features'); save(fig,out,'shap_summary_synthetic')
    for kind in ('noise','drift'):
        rows=sorted([r for r in report.get('robustness',[]) if r['kind']==kind],key=lambda r:r['level'])
        if not rows: print(f'Skipped {kind}: experiment not saved'); continue
        x=vector([r['level'] for r in rows]); auc=vector([r['auc'] for r in rows],len(x))
        if np.any((auc<0)|(auc>1)) or np.any(x<0) or len(np.unique(x))!=len(x): raise ValueError('Invalid robustness results')
        fig,ax=plt.subplots(figsize=(6,4)); ax.plot(x,auc,marker='o',label='Full UAFT + HBKI')
        ax.set(xlabel=f'{kind.title()} magnitude (training SD units)',ylabel='ROC-AUC',ylim=(0,1),title=f'Synthetic {kind} robustness'); ax.legend(); save(fig,out,f'{kind}_robustness_synthetic')
    if report.get('ablation'):
        ablation={k:{m:(np.nan if v is None else v) for m,v in r.items()} for k,r in report['ablation'].items()}
        for ext in ('pdf','png'): plot_ablation(ablation,out/f'ablation.{ext}')
    real=src/'real'/'real_predictions.npz'
    if real.exists():
        with np.load(real,allow_pickle=False) as d:
            y=vector(d['blood_true'])
            calibration_plot(y,[(k,d[f'{k}_mean'],d[f'{k}_std']) for k in ('pooled','ugtl')],out,'real_calibration')
    else: print('Skipped real calibration: run novel_transfer_learning.py first')
    print('Figures saved in',out.resolve())
    print('No real-data SHAP or baseline robustness figures: those experiments are not saved by the current pipeline.')

if __name__=='__main__':
    main()
