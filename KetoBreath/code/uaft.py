import torch
import torch.nn as nn
import numpy as np

class UncertaintyAwareTransformer(nn.Module):
    """
    An ensemble of Transformer encoders that predicts mean and log-variance for each gas.
    Uses heteroscedastic uncertainty quantification with optional ensemble for improved calibration.
    Input shape: (batch, seq_len, num_features)
    Output: tuple (mean, logvar) for the gas channels.
    Standard self-attention; uncertainty is estimated at the output.
    Members are jointly trained with shared projection and heads, not independent deep ensembles.
    Flow and CO2 are used as auxiliary features but not predicted.
    """
    def __init__(self, input_dim=6, num_gas=5, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=128, dropout=0.1, ensemble_size=3, max_seq_len=512):
        super().__init__()
        if ensemble_size < 1 or max_seq_len < 1:
            raise ValueError("ensemble_size and max_seq_len must be positive")
        self.max_seq_len = max_seq_len
        self.input_dim = input_dim
        self.num_gas = num_gas
        self.d_model = d_model
        self.ensemble_size = ensemble_size
        self.dropout = dropout

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        self.position_embedding = nn.Parameter(torch.empty(1, max_seq_len, d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        # Create ensemble of Transformer encoders
        self.ensemble = nn.ModuleList([
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                         dim_feedforward=dim_feedforward,
                                         dropout=dropout, activation='gelu', batch_first=True),
                num_layers=num_layers
            )
            for _ in range(ensemble_size)
        ])

        # Output heads: one for mean, one for log-variance, per gas
        self.mean_head = nn.Linear(d_model, num_gas)
        self.logvar_head = nn.Linear(d_model, num_gas)
        # Initialize output layers with small weights to prevent large outputs
        nn.init.xavier_uniform_(self.mean_head.weight)
        nn.init.xavier_uniform_(self.logvar_head.weight)
        nn.init.constant_(self.mean_head.bias, 0.0)
        nn.init.constant_(self.logvar_head.bias, 0.0)  # Unit initial variance for standardized targets

    def forward(self, x, return_ensemble=False):
        """
        x: Tensor of shape (batch, seq_len, input_dim)
        Returns:
            mean: Tensor (batch, num_gas)
            logvar: Tensor (batch, num_gas) (clamped for stability)
            If return_ensemble=True, also returns list of individual ensemble member predictions
        """
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError("Expected (batch, seq_len, input_dim)")
        if not 1 <= x.shape[1] <= self.max_seq_len:
            raise ValueError("Invalid sequence length")
        x = self.input_proj(x)
        x = x + self.position_embedding[:, :x.shape[1], :]

        # Get predictions from each ensemble member
        ensemble_means = []
        ensemble_logvars = []

        for i in range(self.ensemble_size):
            # Pass through transformer encoder
            x_encoded = self.ensemble[i](x)  # (batch, seq_len, d_model)
            # We take the output of the last time step for prediction
            x_last = x_encoded[:, -1, :]  # (batch, d_model)

            mean = self.mean_head(x_last)      # (batch, num_gas)
            logvar = self.logvar_head(x_last)  # (batch, num_gas)
            # Clamp logvar to prevent extreme values
            logvar = torch.clamp(logvar, min=-6.0, max=6.0)

            ensemble_means.append(mean)
            ensemble_logvars.append(logvar)

        # Stack ensemble predictions
        ensemble_means = torch.stack(ensemble_means, dim=0)   # (ensemble_size, batch, num_gas)
        ensemble_logvars = torch.stack(ensemble_logvars, dim=0)  # (ensemble_size, batch, num_gas)

        # Compute mean and variance across ensemble
        mean_of_means = torch.mean(ensemble_means, dim=0)
        # Variance of means (epistemic uncertainty)
        var_of_means = torch.var(ensemble_means, dim=0, unbiased=False)
        # Average of predicted variances (aleatoric uncertainty)
        # Convert logvar to var: var = exp(logvar)
        vars_from_logvar = torch.exp(ensemble_logvars)
        mean_vars = torch.mean(vars_from_logvar, dim=0)
        # Total variance = aleatoric + epistemic
        total_var = mean_vars + var_of_means
        # Convert back to logvar for consistency
        total_logvar = torch.log(total_var + 1e-8)

        if return_ensemble:
            return mean_of_means, total_logvar, ensemble_means, ensemble_logvars
        else:
            return mean_of_means, total_logvar

    def predict_with_uncertainty(self, x, num_samples=100):
        """Combine ensemble and MC-dropout moments; return mean and STD, not logvar."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        modes = [(module, module.training) for module in self.modules()]
        means, logvars = [], []
        try:
            self.train()
            with torch.no_grad():
                for _ in range(num_samples):
                    mean, logvar = self(x)
                    means.append(mean)
                    logvars.append(logvar)
        finally:
            for module, mode in modes:
                module.training = mode
        means = torch.stack(means)
        logvars = torch.stack(logvars)
        total_var = torch.exp(logvars).mean(dim=0) + means.var(dim=0, unbiased=False)
        return means.mean(dim=0), total_var.clamp_min(1e-8).sqrt()


def heteroscedastic_loss(y_true, y_mean, y_logvar):
    """
    Heteroscedastic Gaussian loss: log(var) + (y - mu)^2 / var
    where var = exp(logvar)
    y_true, y_mean, y_logvar: Tensors of same shape (batch, num_gas) or (batch,) if single gas.
    Returns scalar loss (mean over batch and gases).
    """
    # Ensure same shape
    if y_true.dim() == 1:
        y_true = y_true.unsqueeze(-1)
    if y_mean.dim() == 1:
        y_mean = y_mean.unsqueeze(-1)
    if y_logvar.dim() == 1:
        y_logvar = y_logvar.unsqueeze(-1)

    if not (y_true.shape == y_mean.shape == y_logvar.shape):
        raise ValueError("Target, mean and log variance shapes must match")
    var = torch.exp(y_logvar.clamp(-6.0, 6.0))
    loss = torch.log(var) + (y_true - y_mean)**2 / var
    return loss.mean()

def standardize_targets(y_train, y_val=None, y_test=None):
    """
    Standardize targets to zero mean, unit variance using training set statistics.
    Returns standardized versions and the mean/std used for standardization.
    """
    y_mean = np.mean(y_train, axis=0)
    y_std = np.std(y_train, axis=0)
    # Avoid division by zero
    y_std = np.where(y_std < 1e-6, 1.0, y_std)

    y_train_std = (y_train - y_mean) / y_std
    y_val_std = (y_val - y_mean) / y_std if y_val is not None else None
    y_test_std = (y_test - y_mean) / y_std if y_test is not None else None

    return y_train_std, y_val_std, y_test_std, y_mean, y_std

def standardize_features(X_train, X_val=None, X_test=None):
    """
    Standardize features to zero mean, unit variance using training set statistics.
    Returns standardized versions and the mean/std used for standardization.
    """
    axes = tuple(range(np.ndim(X_train) - 1)) or (0,)
    X_mean = np.mean(X_train, axis=axes)
    X_std = np.std(X_train, axis=axes)
    # Avoid division by zero
    X_std = np.where(X_std < 1e-6, 1.0, X_std)

    X_train_std = (X_train - X_mean) / X_std
    X_val_std = (X_val - X_mean) / X_std if X_val is not None else None
    X_test_std = (X_test - X_mean) / X_std if X_test is not None else None

    return X_train_std, X_val_std, X_test_std, X_mean, X_std

def compute_uncertainty_calibration(y_true, y_mean, y_logvar, num_bins=15):
    """
    Compute uncertainty calibration metrics and return reliability diagram data.
    Adapted from classification uncertainty calibration to regression.
    """
    # Convert to numpy for easier binning
    if torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch.is_tensor(y_mean):
        y_mean = y_mean.detach().cpu().numpy()
    if torch.is_tensor(y_logvar):
        y_logvar = y_logvar.detach().cpu().numpy()

    y_true, y_mean, y_logvar = map(np.asarray, (y_true, y_mean, y_logvar))
    if not (y_true.shape == y_mean.shape == y_logvar.shape) or y_true.size == 0:
        raise ValueError("Calibration inputs must have equal nonempty shapes")
    if not all(np.isfinite(v).all() for v in (y_true, y_mean, y_logvar)):
        raise ValueError("Calibration inputs must be finite")
    if num_bins < 1:
        raise ValueError("num_bins must be positive")
    from scipy.stats import norm
    var = np.exp(np.clip(y_logvar.astype(float), -50, 50))
    std = np.sqrt(var)
    z_scores = np.abs((y_true - y_mean) / std)
    confidence_levels = np.linspace(0.05, 0.95, num_bins) if num_bins > 1 else np.array([0.5])
    z_thresholds = norm.ppf((1 + confidence_levels) / 2)

    empirical_probs = []
    for i, threshold in enumerate(z_thresholds):
        # Fraction of points where |z| <= threshold (should equal confidence_levels[i])
        empirical_prob = np.mean(z_scores <= threshold)
        empirical_probs.append(empirical_prob)

    # Expected Calibration Error (ECE) for regression
    ece = np.mean(np.abs(np.array(empirical_probs) - confidence_levels))

    # Also compute negative log likelihood
    nll = 0.5 * np.log(2 * np.pi * var) + 0.5 * (y_true - y_mean)**2 / var
    mean_nll = np.mean(nll)

    return {
        'ece': ece,
        'mean_nll': mean_nll,
        'confidence_levels': confidence_levels,
        'empirical_probs': empirical_probs,
        'z_scores_mean': np.mean(z_scores),
        'z_scores_std': np.std(z_scores)
    }