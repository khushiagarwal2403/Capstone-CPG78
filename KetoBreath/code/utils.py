"""Validated time-series, regression evaluation and plotting utilities.
Gaussian interval metrics assume moment-matched Gaussian predictive distributions.
"""
from pathlib import Path
import numpy as np
from scipy.stats import norm
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _array(value, name):
    a = np.asarray(value, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError(f'{name} must be nonempty and finite')
    return a


def _vector(value, name):
    a = _array(value, name)
    if a.ndim != 1:
        raise ValueError(f'{name} must be one-dimensional; select a single target explicitly')
    return a


def _paired(y_true, y_pred):
    y, p = _vector(y_true, 'y_true'), _vector(y_pred, 'y_pred')
    if y.shape != p.shape:
        raise ValueError('Truth and prediction shapes must match')
    return y, p


def _gaussian(y_true, y_mean, y_std):
    y, m = _paired(y_true, y_mean)
    s = _vector(y_std, 'y_std')
    if s.shape != y.shape or np.any(s < 0):
        raise ValueError('Standard deviations must match targets and be nonnegative')
    return y, m, s


def _confidence(ci):
    if not 0 < ci < 1:
        raise ValueError('Confidence level must lie strictly between 0 and 1')
    return norm.ppf((1 + ci) / 2)


def create_windows(data, window_len=30, step=1, target_keys=None, *, feature_keys=None, subject_ids=None, return_indices=False):
    """Predict index start+window_len from earlier observations only.

    Call separately for each subject, or supply subject_ids to skip windows
    crossing a subject boundary. Preserve explicit feature/target order.
    Optional third return value contains actual target indices in data.
    """
    _integer(window_len, 'window_len')
    _integer(step, 'step')
    if not data:
        raise ValueError('No input signals')
    features = list(data) if feature_keys is None else list(feature_keys)
    targets = list(data) if target_keys is None else list(target_keys)
    if not features or not targets or len(set(features)) != len(features) or len(set(targets)) != len(targets):
        raise ValueError('Feature and target keys must be nonempty and unique')
    arrays = {k: _vector(data[k], k) for k in dict.fromkeys(features + targets)}
    n = len(arrays[features[0]])
    if any(len(a) != n for a in arrays.values()):
        raise ValueError('All input and target signals must have equal length')
    starts = np.arange(0, n-window_len, step, dtype=int)
    if subject_ids is not None:
        ids = np.asarray(subject_ids)
        if ids.shape != (n,):
            raise ValueError('subject_ids must match signal length')
        changes = np.r_[0, np.cumsum(ids[1:] != ids[:-1])]
        starts = starts[changes[starts] == changes[starts+window_len]]
    if not starts.size:
        raise ValueError('No valid windows with a next-step target')
    indices = starts + window_len
    matrix = np.column_stack([arrays[k] for k in features])
    X = matrix[starts[:, None] + np.arange(window_len)]
    y = {k: arrays[k][indices] for k in targets}
    return (X, y, indices) if return_indices else (X, y)


def compute_r2(y_true, y_pred):
    """Return NaN for undefined R² (constant truth or fewer than 2 points)."""
    y, p = _paired(y_true, y_pred)
    if y.size < 2 or np.all(y == y[0]):
        return float('nan')
    return float(r2_score(y, p))


def calibration_curve(y_true, y_mean, y_std, num_bins=10):
    """Marginal central-interval calibration across nominal levels."""
    _integer(num_bins, 'num_bins')
    y, m, s = _gaussian(y_true, y_mean, y_std)
    levels = np.linspace(.05, .95, num_bins) if num_bins > 1 else np.array([.5])
    observed = np.array([np.mean(np.abs(y-m) <= _confidence(c)*s) for c in levels])
    return levels, observed


def expected_calibration_error(y_true, y_mean, y_std, num_bins=10):
    """Mean absolute marginal coverage error, not classification ECE."""
    levels, observed = calibration_curve(y_true, y_mean, y_std, num_bins)
    return float(np.mean(np.abs(levels-observed)))


def prediction_interval_coverage(y_true, y_mean, y_std, ci=.9):
    y, m, s = _gaussian(y_true, y_mean, y_std)
    return float(np.mean(np.abs(y-m) <= _confidence(ci)*s))


def mean_prediction_interval_width(y_std, ci=.9):
    s = _vector(y_std, 'y_std')
    if np.any(s < 0):
        raise ValueError('Negative standard deviation')
    return float(2*_confidence(ci)*np.mean(s))


def gaussian_nll(y_true, y_mean, y_std):
    y, m, s = _gaussian(y_true, y_mean, y_std)
    if np.any(s == 0):
        raise ValueError('Gaussian NLL requires strictly positive standard deviations')
    return float(np.mean(.5*np.log(2*np.pi)+np.log(s)+.5*((y-m)/s)**2))


def gaussian_crps(y_true, y_mean, y_std):
    y, m, s = _gaussian(y_true, y_mean, y_std)
    score = np.abs(y-m)
    mask = s > 0
    z = (y[mask]-m[mask])/s[mask]
    score[mask] = s[mask]*(z*(2*norm.cdf(z)-1)+2*norm.pdf(z)-1/np.sqrt(np.pi))
    return float(np.mean(score))


def interval_score(y_true, y_mean, y_std, ci=.9):
    y, m, s = _gaussian(y_true, y_mean, y_std)
    z = _confidence(ci)
    lo, hi = m-z*s, m+z*s
    return float(np.mean(hi-lo+2/(1-ci)*(np.maximum(lo-y,0)+np.maximum(y-hi,0))))


def credible_interval_coverage(posterior_samples, y_true, ci=.9):
    _confidence(ci)
    y = _vector(y_true, 'y_true')
    draws = _array(posterior_samples, 'posterior_samples')
    if draws.ndim != 2 or draws.shape[1] != len(y) or draws.shape[0] < 2:
        raise ValueError('Expected samples shaped (num_draws >= 2, num_targets)')
    lo, hi = np.quantile(draws, [(1-ci)/2,(1+ci)/2], axis=0)
    return float(np.mean((y >= lo)&(y <= hi)))


def _save(fig, save_path):
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=300)
    finally:
        plt.close(fig)


def _plot_prediction(time_minutes, y_true, y_mean, y_std, save_path, label, ylabel):
    y, m, s = _gaussian(y_true, y_mean, y_std)
    t = _vector(time_minutes, 'time_minutes')
    if t.shape != y.shape or np.any(np.diff(t) < 0):
        raise ValueError('Time must match targets and be nondecreasing; plot one subject at a time')
    z = _confidence(.9)
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(t,y,label='Ground truth')
    ax.plot(t,m,label=label)
    ax.fill_between(t,m-z*s,m+z*s,alpha=.2,label='90% Gaussian prediction interval')
    ax.set(xlabel='Time (minutes)',ylabel=ylabel)
    ax.legend()
    _save(fig,save_path)


def plot_uaft_accuracy(time_minutes, y_true, y_mean, y_std, save_path):
    _plot_prediction(time_minutes,y_true,y_mean,y_std,save_path,'UAFT mean','Acetone (ppm)')


def plot_hbki_uncertainty(time_minutes, y_true, posterior_mean, posterior_std, save_path, *, ylabel='Ketosis score (0–100)'):
    _plot_prediction(time_minutes,y_true,posterior_mean,posterior_std,save_path,'HBKI mean',ylabel)


def plot_ablation(metrics_dict, save_path):
    if not metrics_dict:
        raise ValueError('No ablation results')
    names = list(metrics_dict)
    fig, axes = plt.subplots(2,1,figsize=(max(8,len(names)*1.6),7),sharex=True)
    for ax,key,label in zip(axes,['r2','ece'],['R²','Marginal calibration error']):
        vals = [float(metrics_dict[n].get(key,np.nan)) for n in names]
        for i,v in enumerate(vals):
            if np.isfinite(v):
                ax.bar(i,v)
                ax.annotate(f'{v:.3f}',(i,v),ha='center',va='bottom' if v>=0 else 'top')
            else:
                ax.text(i,0,'N/A',ha='center',va='bottom')
        ax.set_ylabel(label)
        ax.axhline(0,linewidth=.7)
    axes[-1].set_xticks(range(len(names)),names,rotation=20,ha='right')
    _save(fig,save_path)


def load_peerj_dataset(filepath):
    """Load five numeric columns; sort by subject and Unix time.
    time_hours is elapsed time from the first observation of each subject.
    No imputation or deduplication is performed.
    """
    data = np.loadtxt(filepath,comments='#',ndmin=2)
    if data.shape[1] != 5 or not data.size or not np.isfinite(data).all():
        raise ValueError('Expected five finite numeric columns')
    if np.any(data[:,0] != np.floor(data[:,0])):
        raise ValueError('Subject IDs must be integers')
    data = data[np.lexsort((data[:,1],data[:,0]))]
    ids = data[:,0].astype(int)
    timestamp = data[:,1]
    hours = np.empty(len(ids))
    for sid in np.unique(ids):
        mask = ids == sid
        hours[mask] = (timestamp[mask]-timestamp[mask][0])/3600
    return dict(user_id=ids,timestamp=timestamp,time_hours=hours,blood_mM=data[:,2],breath_aces=data[:,3],breath_ppm=data[:,4])


if __name__ == '__main__':
    X,y,idx = create_windows({'signal':np.arange(10)},3,2,return_indices=True)
    assert np.array_equal(idx,[3,5,7,9])
    assert np.array_equal(X[:,-1,0]+1,y['signal'])
    print('Sliding-window self-test passed:',X.shape)


class BreathQualityScore:
    """Paper Eq. 9: fixed weights, training-only min-max normalization.
    Columns: CO2, flow, humidity, temperature, stability. Not clinical quality.
    """
    weights = np.array([.35,.20,.15,.10,.20])
    def fit(self, X):
        X = np.asarray(X,float)
        if X.ndim != 2 or X.shape[1]!=5 or not np.isfinite(X).all():
            raise ValueError("Expected finite five-column quality matrix")
        self.lo = X.min(0); self.span = np.maximum(X.max(0)-self.lo,1e-8)
        return self
    def transform(self,X):
        X = np.asarray(X,float)
        if X.shape[-1]!=5 or not np.isfinite(X).all(): raise ValueError("Invalid quality matrix")
        return np.clip((X-self.lo)/self.span,0,1) @ self.weights


def fit_std_scale(y, mean, std):
    """Select scalar calibration on validation only, including no scaling.
    Objective: marginal central interval ECE; ties favor no adjustment.
    """
    y, mean, std = _gaussian(y, mean, std)
    candidates = np.unique(np.r_[1., np.exp(np.linspace(-2, 2, 81))])
    return float(min(candidates, key=lambda a: (expected_calibration_error(y, mean, std*a), abs(np.log(a)))))
