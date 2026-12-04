"""Adaptive Bayesian linear regression for ketosis estimation.

Fit on training data only. Feature reweighting is a heuristic, not a fully
hierarchical Bayesian model. Predictive std is conditional on fitted weights
and point-valued inputs; it does not propagate upstream input uncertainty.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from utils import (compute_r2, expected_calibration_error,
                   prediction_interval_coverage, mean_prediction_interval_width,
                   gaussian_nll, gaussian_crps, interval_score)


class AdaptiveBayesianRidge(RegressorMixin, BaseEstimator):
    def __init__(self, alpha_1=1e-6, alpha_2=1e-6,
                 lambda_1=1e-6, lambda_2=1e-6,
                 compute_score=True, fit_intercept=True,
                 n_iter=300, tol=1e-3, random_state=None,
                 max_weight_iter=30, damping=0.5, weight_floor=0.05):
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.compute_score = compute_score
        self.fit_intercept = fit_intercept
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = random_state  # BayesianRidge is deterministic
        self.max_weight_iter = max_weight_iter
        self.damping = damping
        self.weight_floor = weight_floor

    def _new_model(self):
        # sklearn renamed n_iter to max_iter in version 1.3.
        from inspect import signature
        key = 'max_iter' if 'max_iter' in signature(BayesianRidge).parameters else 'n_iter'
        return BayesianRidge(alpha_1=self.alpha_1, alpha_2=self.alpha_2,
                             lambda_1=self.lambda_1, lambda_2=self.lambda_2,
                             compute_score=self.compute_score,
                             fit_intercept=self.fit_intercept, tol=self.tol,
                             **{key: self.n_iter})

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        if len(y) < 2:
            raise ValueError('At least two training observations required.')
        if not (0 < self.damping <= 1 and 0 < self.weight_floor <= 1 and
                self.max_weight_iter >= 1 and self.n_iter >= 1 and self.tol > 0):
            raise ValueError('Invalid iteration, damping, floor or tolerance settings.')
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler(with_mean=self.fit_intercept).fit(X)
        Z = self.scaler_.transform(X)
        # Reset all learned weights every fit. Mean weight is one.
        w = np.ones(self.n_features_in_)
        self.iteration_history_ = [w.copy()]
        self.converged_ = False
        for _ in range(self.max_weight_iter):
            model = self._new_model().fit(Z * w, y)
            importance = np.abs(model.coef_ * w)
            if importance.sum() > 1e-12:
                target = importance / importance.mean()
                target = self.weight_floor + (1-self.weight_floor)*target
            else:
                target = np.ones_like(w)
            new = (1-self.damping)*w + self.damping*target
            change = np.mean(np.abs(new-w))
            w = new
            self.iteration_history_.append(w.copy())
            if change < self.tol:
                self.converged_ = True
                break
        self.feature_weights_ = w
        self.base_model_ = self._new_model().fit(Z*w, y)
        # Effective coefficients expressed in original input units.
        self.coef_ = self.base_model_.coef_ * w / self.scaler_.scale_
        center = self.scaler_.mean_ if self.fit_intercept else np.zeros_like(w)
        self.intercept_ = float(self.base_model_.intercept_ - center @ self.coef_)
        return self

    def predict(self, X, return_std=False):
        check_is_fitted(self, ['base_model_', 'scaler_', 'feature_weights_'])
        X = check_array(X, dtype=np.float64)
        return self.base_model_.predict(self.scaler_.transform(X)*self.feature_weights_,
                                        return_std=return_std)

    def get_feature_weights(self):
        check_is_fitted(self, 'feature_weights_')
        return self.feature_weights_.copy()

    def get_iteration_history(self):
        check_is_fitted(self, 'iteration_history_')
        return np.asarray(self.iteration_history_).copy()


def hbki_fit(X_train, y_train):
    return AdaptiveBayesianRidge().fit(X_train, y_train)


def hbki_predict(model, X_test):
    return model.predict(X_test, return_std=True)


def _vec(x):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError('Expected a nonempty finite one-dimensional array.')
    return a


def compute_metrics(y_true, y_pred, y_std=None):
    y, p = _vec(y_true), _vec(y_pred)
    if y.shape != p.shape:
        raise ValueError('Target and prediction shapes differ.')
    out = dict(r2=compute_r2(y,p), mae=float(np.mean(abs(y-p))),
               rmse=float(np.sqrt(np.mean((y-p)**2))))
    if y_std is not None:
        s = _vec(y_std)
        if s.shape != y.shape or np.any(s <= 0):
            raise ValueError('Probabilistic metrics require matching positive standard deviations.')
        out.update(ece=expected_calibration_error(y,p,s),
                   coverage_90=prediction_interval_coverage(y,p,s,ci=.9),
                   interval_width_90=mean_prediction_interval_width(s,ci=.9),
                   nll=gaussian_nll(y,p,s), crps=gaussian_crps(y,p,s),
                   interval_score_90=interval_score(y,p,s,ci=.9))
    return out


def credible_interval_coverage_from_samples(y_true, lower, upper):
    """Legacy name: empirical coverage of explicitly supplied interval bounds."""
    y, lo, hi = map(_vec, (y_true, lower, upper))
    if y.shape != lo.shape or y.shape != hi.shape or np.any(lo > hi):
        raise ValueError('Invalid interval bounds.')
    return float(np.mean((y >= lo) & (y <= hi)))


def predict_hbki(X_train, y_train, X_test, y_test=None):
    model = hbki_fit(X_train, y_train)
    mean, std = hbki_predict(model, X_test)
    return model, mean, std, None if y_test is None else compute_metrics(y_test, mean, std)


def linear_shap_values(model, X, background):
    """Exact interventional linear SHAP; not conditional SHAP for correlated inputs."""
    if not isinstance(model, AdaptiveBayesianRidge):
        raise TypeError('Expected a fitted AdaptiveBayesianRidge, not a UAFT model.')
    check_is_fitted(model, 'coef_')
    X, background = check_array(X), check_array(background)
    if X.shape[1] != model.n_features_in_ or background.shape[1] != model.n_features_in_:
        raise ValueError('Feature counts must match fitted model.')
    ref = background.mean(axis=0)
    base = float(model.predict(ref[None,:])[0])
    return (X-ref)*model.coef_, base


def shap_guided_feature_selection(model, X, y=None, feature_names=None, threshold=.01):
    """Select features using TRAINING X only, with a fitted training HBKI model.

    y is retained for compatibility; selection uses the fitted model, not labels.
    Threshold must be fixed in advance or chosen on validation data.
    """
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be in [0, 1].')
    X = check_array(X)
    if feature_names is not None and len(feature_names) != X.shape[1]:
        raise ValueError('Feature name count mismatch.')
    values, _ = linear_shap_values(model, X, X)
    importance = np.mean(np.abs(values), axis=0)
    if importance.sum() <= 1e-12:
        return np.arange(X.shape[1])
    importance /= importance.sum()
    selected = np.flatnonzero(importance >= threshold)
    return selected if selected.size else np.array([importance.argmax()])


def create_deterministic_baseline(X_train, y_train):
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(), Ridge(alpha=1e-6)).fit(X_train, y_train)


def predict_deterministic(model, X_test):
    """No predictive distribution: return None rather than invented uncertainty."""
    return model.predict(X_test), None


class LocalAttentionHBKI:
    """Eq. 12-inspired fixed reliability attention on gas feature groups.
    Variances are standardized before use. Context remains ungated because
    its measurement uncertainty is unknown. Global Bayesian weights are fit
    after gating; no claim of learned gradient attention or full hierarchy.
    """
    def __init__(self, attention=True): self.attention=attention
    def design(self,X,V):
        Z=self.scaler.transform(X)
        V=np.asarray(V,float)
        if V.ndim!=2 or len(V)!=len(Z) or V.shape[1]>Z.shape[1] or np.any(V<0) or not np.isfinite(V).all():
            raise ValueError("Invalid local variance")
        k=V.shape[1]
        if self.attention:
            r=1/(1+V/self.scaler.scale_[:k]**2)
            Z[:,:k]*=r/r.mean(axis=1,keepdims=True)
        return Z
    def fit(self,X,V,y):
        self.scaler=StandardScaler().fit(X)
        self.model=BayesianRidge().fit(self.design(X,V),y)
        return self
    def predict(self,X,V):
        return self.model.predict(self.design(X,V),return_std=True)
    def predict_propagated(self,X,V):
        """Moment propagation for independent Gaussian gas inputs, fixed gates.
        Conditional residual noise may already contain upstream error; report
        calibrated and conditional variants separately, not clinical certainty.
        """
        m,s=self.predict(X,V); k=V.shape[1]
        W=np.asarray(V,float)/self.scaler.scale_[:k]**2
        if self.attention:
            r=1/(1+W); W=W*(r/r.mean(axis=1,keepdims=True))**2
        extra=W @ (self.model.coef_[:k]**2+np.maximum(np.diag(self.model.sigma_)[:k],0))
        return m,np.sqrt(s*s+extra)
    def explain(self,X,V,background):
        Z=self.design(X,V); base=background.mean(0)
        return (Z-base)*self.model.coef_, float(self.model.predict(base[None])[0])
