"""Real-data LOSO comparison of adaptive and fixed Bayesian Ridge.

Uses the same causal features and subject ordering as novel_transfer_learning.
This is breath-acetone-to-blood estimation, not validation of multi-gas UAFT.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from hbki import AdaptiveBayesianRidge
from utils import load_peerj_dataset
from novel_transfer_learning import prepare, metrics

ROOT = Path(__file__).resolve().parents[1]
FEATURE_NAMES = ['breath_ppm', 'rolling_mean', 'rolling_std', 'rate_ppm_per_hour']


def evaluate(data, window_len=10, history_hours=48., gap_hours=24.):
    X, y, ids, t = prepare(data, window_len, history_hours, gap_hours)
    predictions = {k: np.full((len(y), 2), np.nan) for k in ('fixed', 'adaptive')}
    weights = []
    for sid in np.unique(ids):
        tr = ids != sid
        te = ~tr
        # AdaptiveBayesianRidge already fits its own training-only scaler.
        adaptive = AdaptiveBayesianRidge().fit(X[tr], y[tr])
        scaler = StandardScaler().fit(X[tr])
        fixed = BayesianRidge().fit(scaler.transform(X[tr]), y[tr])
        for key, model, test in [('adaptive', adaptive, X[te]),
                                 ('fixed', fixed, scaler.transform(X[te]))]:
            mean, std = model.predict(test, return_std=True)
            predictions[key][te] = np.column_stack((mean, np.maximum(std, 1e-6)))
        weights.append(dict(subject=int(sid), **dict(zip(FEATURE_NAMES, adaptive.get_feature_weights()))))
    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise RuntimeError('Incomplete or nonfinite predictions')
    return y, ids, t, predictions, pd.DataFrame(weights)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT/'data/peerj-08-9969-s006.txt')
    ap.add_argument('--output', type=Path, default=ROOT/'results/v3/real_baseline')
    ap.add_argument('--window-len', type=int, default=10)
    ap.add_argument('--history-hours', type=float, default=48.)
    ap.add_argument('--gap-hours', type=float, default=24.)
    args = ap.parse_args()
    y, ids, t, p, weights = evaluate(load_peerj_dataset(args.data), args.window_len, args.history_hours, args.gap_hours)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame({k: metrics(y, v) for k, v in p.items()}).T
    rows = []
    for sid in np.unique(ids):
        mask = ids == sid
        for key, pred in p.items():
            rows.append(dict(subject=int(sid), method=key, n=int(mask.sum()), **metrics(y[mask], pred[mask])))
    per = pd.DataFrame(rows)
    per.to_csv(out/'per_subject_metrics.csv', index=False)
    weights.to_csv(out/'fold_feature_weights.csv', index=False)
    summary.to_csv(out/'real_metrics.csv')
    per.groupby('method')[list(summary.columns)].mean().to_csv(out/'macro_metrics.csv')
    np.savez_compressed(out/'real_predictions.npz', subject_id=ids, timestamp=t, blood_true=y,
                        **{f'{k}_{q}':v[:,i] for k,v in p.items() for i,q in enumerate(('mean','std'))})
    config = dict(n_samples=len(y), n_subjects=len(np.unique(ids)), window_len=args.window_len,
                  history_hours=args.history_hours, gap_hours=args.gap_hours,
                  nominal_coverage=.9, target='blood beta-HB (mM)')
    (out/'config.json').write_text(json.dumps(config, indent=2))
    msg = f"{len(y)} observations, {len(np.unique(ids))} subjects\n" + summary.to_string(float_format=lambda v:f'{v:.5f}')
    msg += '\nCoverage should be close to 0.9; higher alone is not better.\n'
    (out/'real_evaluation.txt').write_text(msg)
    print(msg)


if __name__ == '__main__':
    main()
