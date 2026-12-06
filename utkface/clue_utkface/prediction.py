"""Predictive distributions for every method, on the original target scale.

Each ``predict_*`` function runs a model over a loader and returns a dictionary
with arrays of shape ``[n, 1]`` in years:

* ``y_true``, ``y_pred``: targets and predictive means;
* ``epistemic_var``, ``aleatoric_var``, ``predictive_var``: the variance
  decomposition, with ``predictive_var = epistemic_var + aleatoric_var``;

plus method-specific entries. Targets are standardised during training, so
means are mapped back with the training-split scaler and variances are
multiplied by the squared target standard deviation.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.distributions import StudentT
from torch.utils.data import DataLoader

from .data.utkface import StandardScaler1D
from .metrics import gaussian_mixture_nll


@torch.no_grad()
def predict_fixed_noise(
    model: nn.Module,
    loader: DataLoader,
    scaler: StandardScaler1D,
    sigma_obs: float,
    device: str,
) -> Dict[str, object]:
    """CLUE with known homoscedastic noise.

    The epistemic variance is the amortised posterior variance tau^2(x) of the
    latent mean f(x); the aleatoric variance is the fixed ``sigma_obs ** 2``.
    """
    model.eval()
    mu_all, epi_all, y_all = [], [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        mu, var_f = model(xb)
        mu_all.append(mu.cpu().numpy())
        epi_all.append(var_f.cpu().numpy())
        y_all.append(yb.numpy())

    mu_norm = np.concatenate(mu_all, axis=0).reshape(-1, 1)
    epi_var_norm = np.concatenate(epi_all, axis=0).reshape(-1, 1)
    y_norm = np.concatenate(y_all, axis=0).reshape(-1, 1)

    y_pred = scaler.inverse_transform(mu_norm)
    y_true = scaler.inverse_transform(y_norm)

    target_std = float(scaler.std_)
    epi_var = epi_var_norm * (target_std ** 2)
    ale_var = np.full_like(epi_var, fill_value=(sigma_obs * target_std) ** 2)
    pred_var = epi_var + ale_var

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "epistemic_var": epi_var,
        "aleatoric_var": ale_var,
        "predictive_var": pred_var,
        "predictive_distribution": "gaussian",
    }


@torch.no_grad()
def predict_variable_noise(
    model: nn.Module,
    loader: DataLoader,
    scaler: StandardScaler1D,
    device: str,
) -> Dict[str, object]:
    """CLUE-H with unknown heteroscedastic noise.

    The model returns Gaussian posteriors over the latent mean f(x) and over
    the latent log noise standard deviation log sigma(x). The aleatoric
    variance is the log-normal mean E[sigma^2] = exp(2 * mu_logsigma + 2 * var_logsigma).
    """
    model.eval()
    mu_all, epi_all, logn_all, vlogn_all, y_all = [], [], [], [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        mu_f, var_f, mu_logsigma, var_logsigma = model(xb)
        mu_all.append(mu_f.cpu().numpy())
        epi_all.append(var_f.cpu().numpy())
        logn_all.append(mu_logsigma.cpu().numpy())
        vlogn_all.append(var_logsigma.cpu().numpy())
        y_all.append(yb.numpy())

    mu_norm = np.concatenate(mu_all, axis=0).reshape(-1, 1)
    epi_var_norm = np.concatenate(epi_all, axis=0).reshape(-1, 1)
    mu_logsigma = np.concatenate(logn_all, axis=0).reshape(-1, 1)
    var_logsigma = np.concatenate(vlogn_all, axis=0).reshape(-1, 1)
    y_norm = np.concatenate(y_all, axis=0).reshape(-1, 1)

    y_pred = scaler.inverse_transform(mu_norm)
    y_true = scaler.inverse_transform(y_norm)

    target_std = float(scaler.std_)
    epi_var = epi_var_norm * (target_std ** 2)
    # E[sigma^2] for log(sigma) ~ N(mu_logsigma, var_logsigma).
    ale_var_norm = np.exp(2.0 * mu_logsigma + 2.0 * var_logsigma)
    ale_var = ale_var_norm * (target_std ** 2)
    pred_var = epi_var + ale_var

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "epistemic_var": epi_var,
        "aleatoric_var": ale_var,
        "predictive_var": pred_var,
        "mu_logsigma": mu_logsigma,
        "var_logsigma": var_logsigma,
        "predictive_distribution": "gaussian",
    }


@torch.no_grad()
def predict_der(
    model: nn.Module,
    loader: DataLoader,
    scaler: StandardScaler1D,
    device: str,
) -> Dict[str, object]:
    """EDR and EDR-ELBO: Normal-Inverse-Gamma head with a Student-t predictive (Appendix B.3).

    With NIG parameters (gamma, nu, alpha, beta) the variance decomposition is
    aleatoric = beta / (alpha - 1) and epistemic = beta / (nu (alpha - 1)). The
    NLL is evaluated under Student-t(2 alpha, gamma, beta (1 + nu) / (nu alpha)).
    """
    model.eval()
    mu_all, v_all, a_all, b_all, y_all = [], [], [], [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        mu, v, alpha, beta = model(xb)
        mu_all.append(mu.cpu().numpy())
        v_all.append(v.cpu().numpy())
        a_all.append(alpha.cpu().numpy())
        b_all.append(beta.cpu().numpy())
        y_all.append(yb.numpy())

    mu_norm = np.concatenate(mu_all, axis=0).reshape(-1, 1)
    v = np.concatenate(v_all, axis=0).reshape(-1, 1)
    alpha = np.concatenate(a_all, axis=0).reshape(-1, 1)
    beta = np.concatenate(b_all, axis=0).reshape(-1, 1)
    y_norm = np.concatenate(y_all, axis=0).reshape(-1, 1)

    y_pred = scaler.inverse_transform(mu_norm)
    y_true = scaler.inverse_transform(y_norm)

    target_std = float(scaler.std_)
    ale_var_norm = beta / np.maximum(alpha - 1.0, 1e-6)
    epi_var_norm = beta / np.maximum(v * (alpha - 1.0), 1e-6)
    pred_var_norm = beta * (1.0 + v) / np.maximum(v * (alpha - 1.0), 1e-6)

    ale_var = ale_var_norm * (target_std ** 2)
    epi_var = epi_var_norm * (target_std ** 2)
    pred_var = pred_var_norm * (target_std ** 2)

    # Student-t predictive marginal of the NIG model.
    df = np.maximum(2.0 * alpha, 1e-6)
    scale_sq = beta * (1.0 + v) / np.maximum(v * alpha, 1e-6)
    scale = np.sqrt(np.maximum(scale_sq, 1e-8))
    scale_orig = scale * target_std

    y_true_t = torch.as_tensor(y_true, dtype=torch.float32).view(-1, 1)
    df_t = torch.as_tensor(df, dtype=torch.float32)
    loc_t = torch.as_tensor(y_pred, dtype=torch.float32)
    scale_t = torch.as_tensor(scale_orig, dtype=torch.float32)
    dist = StudentT(df_t, loc=loc_t, scale=scale_t)
    nll = float(-dist.log_prob(y_true_t).mean().item())

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "epistemic_var": epi_var,
        "aleatoric_var": ale_var,
        "predictive_var": pred_var,
        "student_df": df,
        "student_scale": scale_orig,
        "nll": nll,
        "predictive_distribution": "student_t",
    }


def summarize_sampled_gaussian_predictions(
    mean_samples_norm: np.ndarray,
    var_samples_norm: np.ndarray,
    y_norm: np.ndarray,
    scaler: StandardScaler1D,
) -> Dict[str, object]:
    """Combine ``S`` stochastic Gaussian predictions into a mixture predictive.

    Inputs have shape ``[S, n]`` in standardised units. The epistemic variance is
    the variance of the sampled means, the aleatoric variance is the mean of the
    sampled variances, and the NLL is evaluated under the equally weighted mixture.
    """
    mean_samples_norm = mean_samples_norm.reshape(mean_samples_norm.shape[0], -1)
    var_samples_norm = np.maximum(var_samples_norm.reshape(var_samples_norm.shape[0], -1), 1e-8)
    y_norm = y_norm.reshape(-1)

    mean_norm = mean_samples_norm.mean(axis=0)
    epi_var_norm = mean_samples_norm.var(axis=0)
    ale_var_norm = var_samples_norm.mean(axis=0)
    pred_var_norm = epi_var_norm + ale_var_norm

    y_pred = scaler.inverse_transform(mean_norm.reshape(-1, 1))
    y_true = scaler.inverse_transform(y_norm.reshape(-1, 1))

    target_std = float(scaler.std_)
    epi_var = epi_var_norm.reshape(-1, 1) * (target_std ** 2)
    ale_var = ale_var_norm.reshape(-1, 1) * (target_std ** 2)
    pred_var = pred_var_norm.reshape(-1, 1) * (target_std ** 2)

    component_means = scaler.inverse_transform(mean_samples_norm.reshape(-1, 1)).reshape(mean_samples_norm.shape[0], -1)
    component_vars = var_samples_norm * (target_std ** 2)
    nll = gaussian_mixture_nll(y_true.reshape(-1), component_means, component_vars)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "epistemic_var": epi_var,
        "aleatoric_var": ale_var,
        "predictive_var": pred_var,
        "nll": nll,
    }


@torch.no_grad()
def predict_sampled_gaussian(
    model: nn.Module,
    loader: DataLoader,
    scaler: StandardScaler1D,
    device: str,
    num_samples: int,
    use_mc_dropout: bool,
) -> Dict[str, object]:
    """MC Dropout or MFVI-BNN: ``num_samples`` stochastic forward passes per batch.

    MC Dropout keeps dropout active at evaluation time; MFVI-BNN samples the
    weights of its Bayesian head (``sample=True``). The reported NLL is the
    example-weighted average of the per-batch mixture NLL.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive for sampled Gaussian baselines.")

    model.eval()
    if use_mc_dropout and hasattr(model, "set_mc_dropout"):
        model.set_mc_dropout(True)

    y_true_all, y_pred_all = [], []
    epi_all, ale_all, pred_all = [], [], []
    total_nll = 0.0
    total_examples = 0

    try:
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            mean_samples = []
            var_samples = []
            for _ in range(num_samples):
                if use_mc_dropout:
                    mean, var = model(xb)
                else:
                    mean, var = model(xb, sample=True)
                mean_samples.append(mean.cpu().numpy())
                var_samples.append(var.cpu().numpy())

            batch_pred = summarize_sampled_gaussian_predictions(
                mean_samples_norm=np.stack(mean_samples, axis=0),
                var_samples_norm=np.stack(var_samples, axis=0),
                y_norm=yb.numpy(),
                scaler=scaler,
            )

            batch_size = len(yb)
            y_true_all.append(batch_pred["y_true"])
            y_pred_all.append(batch_pred["y_pred"])
            epi_all.append(batch_pred["epistemic_var"])
            ale_all.append(batch_pred["aleatoric_var"])
            pred_all.append(batch_pred["predictive_var"])
            total_nll += float(batch_pred["nll"]) * batch_size
            total_examples += batch_size
    finally:
        if use_mc_dropout and hasattr(model, "set_mc_dropout"):
            model.set_mc_dropout(False)

    return {
        "y_true": np.concatenate(y_true_all, axis=0),
        "y_pred": np.concatenate(y_pred_all, axis=0),
        "epistemic_var": np.concatenate(epi_all, axis=0),
        "aleatoric_var": np.concatenate(ale_all, axis=0),
        "predictive_var": np.concatenate(pred_all, axis=0),
        "nll": float(total_nll / max(1, total_examples)),
        "predictive_distribution": "gaussian",
        "predictive_samples": int(num_samples),
    }


__all__ = [
    "predict_der",
    "predict_fixed_noise",
    "predict_sampled_gaussian",
    "predict_variable_noise",
    "summarize_sampled_gaussian_predictions",
]
