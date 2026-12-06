"""Point-prediction and uncertainty metrics (Appendix E.5.1).

All functions operate on predictions that have already been transformed back to
the original target scale (years of age).

* RMSE and MAE of the predictive mean.
* NLL of the predictive distribution: Gaussian for CLUE, CLUE-H, MC Dropout and
  MFVI-BNN (sampled baselines use the mixture over predictive samples);
  Student-t for EDR and EDR-ELBO.
* CRPS: closed form for a Gaussian predictive; for a Student-t predictive it is
  estimated from Monte Carlo samples.
* Empirical coverage and mean width of central predictive intervals at the
  nominal levels in ``CALIBRATION_LEVELS``. ``ece`` is the mean absolute gap
  between empirical and nominal coverage over these levels.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.distributions import Normal, StudentT

# Nominal coverage levels of the central predictive intervals.
CALIBRATION_LEVELS: Tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Root-mean-square error and mean absolute error of point predictions."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {"rmse": rmse, "mae": mae}


def gaussian_nll(y_true: np.ndarray, y_mean: np.ndarray, y_var: np.ndarray) -> float:
    """Average negative log-likelihood under independent Gaussians N(y_mean, y_var)."""
    y_true = y_true.reshape(-1)
    y_mean = y_mean.reshape(-1)
    y_var = np.maximum(y_var.reshape(-1), 1e-8)
    return float(np.mean(0.5 * np.log(2.0 * math.pi * y_var) + 0.5 * (y_true - y_mean) ** 2 / y_var))


def gaussian_mixture_nll(
    y_true: np.ndarray,
    component_means: np.ndarray,
    component_vars: np.ndarray,
) -> float:
    """Average NLL under an equally weighted Gaussian mixture.

    ``component_means`` and ``component_vars`` have shape ``[num_components, n]``;
    the mixture log-density is computed with the log-sum-exp trick.
    """
    y_true = y_true.reshape(-1)
    component_means = component_means.reshape(component_means.shape[0], -1)
    component_vars = np.maximum(component_vars.reshape(component_vars.shape[0], -1), 1e-8)

    log_probs = -0.5 * (
        np.log(2.0 * math.pi * component_vars)
        + (y_true[None, :] - component_means) ** 2 / component_vars
    )
    max_log_prob = np.max(log_probs, axis=0, keepdims=True)
    log_mean_prob = max_log_prob + np.log(np.mean(np.exp(log_probs - max_log_prob), axis=0, keepdims=True))
    return float(-np.mean(log_mean_prob))


def gaussian_crps(y_true: np.ndarray, y_mean: np.ndarray, y_var: np.ndarray) -> float:
    """Average closed-form CRPS of Gaussian predictive distributions."""
    y_true_t = torch.as_tensor(y_true, dtype=torch.float32).view(-1)
    y_mean_t = torch.as_tensor(y_mean, dtype=torch.float32).view(-1)
    sigma_t = torch.sqrt(torch.clamp(torch.as_tensor(y_var, dtype=torch.float32).view(-1), min=1e-8))
    z = (y_true_t - y_mean_t) / sigma_t
    pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    crps = sigma_t * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
    return float(crps.mean().item())


def normal_interval_metrics(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    y_var: np.ndarray,
    coverages: Tuple[float, ...] = CALIBRATION_LEVELS,
) -> Dict[str, object]:
    """Exact coverage, interval width and coverage ECE for Gaussian predictive distributions."""
    y_true_t = torch.as_tensor(y_true, dtype=torch.float32).view(-1)
    loc_t = torch.as_tensor(y_mean, dtype=torch.float32).view(-1)
    scale_t = torch.sqrt(torch.clamp(torch.as_tensor(y_var, dtype=torch.float32).view(-1), min=1e-8))
    dist = Normal(loc=loc_t, scale=scale_t)

    result: Dict[str, object] = {
        "uncertainty_metric_method": "exact_gaussian",
        "mc_metric_samples": 0,
        "calibration_levels": [float(coverage) for coverage in coverages],
    }
    gaps: List[float] = []
    for coverage in coverages:
        alpha = 0.5 * (1.0 - coverage)
        lower = dist.icdf(torch.full_like(loc_t, alpha))
        upper = dist.icdf(torch.full_like(loc_t, 1.0 - alpha))
        empirical = float(((y_true_t >= lower) & (y_true_t <= upper)).float().mean().item())
        width = float((upper - lower).mean().item())
        pct = int(round(coverage * 100))
        result[f"coverage_{pct}"] = empirical
        result[f"interval_width_{pct}"] = width
        gaps.append(abs(empirical - coverage))

    interval_ece = float(np.mean(gaps))
    result["ece"] = interval_ece
    result["interval_ece"] = interval_ece
    return result


def build_predictive_distribution(
    pred: Dict[str, object],
) -> Tuple[Normal | StudentT, str]:
    """Return the predictive distribution described by a prediction dictionary.

    A Student-t is used when ``pred`` carries ``student_df``/``student_scale``
    (EDR, EDR-ELBO); otherwise a Gaussian with variance ``predictive_var``.
    """
    loc_t = torch.as_tensor(pred["y_pred"], dtype=torch.float32).view(-1)
    if "student_df" in pred and "student_scale" in pred:
        df_t = torch.as_tensor(pred["student_df"], dtype=torch.float32).view(-1)
        scale_t = torch.clamp(torch.as_tensor(pred["student_scale"], dtype=torch.float32).view(-1), min=1e-8)
        return StudentT(df_t, loc=loc_t, scale=scale_t), "monte_carlo_student_t"

    scale_t = torch.sqrt(torch.clamp(torch.as_tensor(pred["predictive_var"], dtype=torch.float32).view(-1), min=1e-8))
    return Normal(loc=loc_t, scale=scale_t), "monte_carlo_gaussian"


def sample_interval_and_crps_metrics(
    pred: Dict[str, object],
    num_samples: int,
    coverages: Tuple[float, ...] = CALIBRATION_LEVELS,
) -> Dict[str, object]:
    """Monte Carlo CRPS, coverage, interval width and coverage ECE.

    CRPS uses the energy form E|X - y| - 0.5 E|X - X'| with two independent sets
    of ``num_samples`` predictive samples; intervals use empirical quantiles.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive for sample-based uncertainty metrics.")

    y_true_t = torch.as_tensor(pred["y_true"], dtype=torch.float32).view(-1)
    dist, method = build_predictive_distribution(pred)
    samples_a = dist.sample((num_samples,))
    samples_b = dist.sample((num_samples,))
    if samples_a.ndim == 3 and samples_a.shape[-1] == 1:
        samples_a = samples_a.squeeze(-1)
        samples_b = samples_b.squeeze(-1)

    abs_err = (samples_a - y_true_t.unsqueeze(0)).abs().mean(dim=0)
    abs_pair = (samples_a - samples_b).abs().mean(dim=0)

    result: Dict[str, object] = {
        "crps": float((abs_err - 0.5 * abs_pair).mean().item()),
        "uncertainty_metric_method": method,
        "mc_metric_samples": int(num_samples),
        "calibration_levels": [float(coverage) for coverage in coverages],
    }
    gaps: List[float] = []
    for coverage in coverages:
        alpha = 0.5 * (1.0 - coverage)
        lower = torch.quantile(samples_a, alpha, dim=0)
        upper = torch.quantile(samples_a, 1.0 - alpha, dim=0)
        empirical = float(((y_true_t >= lower) & (y_true_t <= upper)).float().mean().item())
        width = float((upper - lower).mean().item())
        pct = int(round(coverage * 100))
        result[f"coverage_{pct}"] = empirical
        result[f"interval_width_{pct}"] = width
        gaps.append(abs(empirical - coverage))

    interval_ece = float(np.mean(gaps))
    result["ece"] = interval_ece
    result["interval_ece"] = interval_ece
    return result


def uncertainty_metrics(
    pred: Dict[str, object],
    mc_metric_samples: int,
    coverages: Tuple[float, ...] = CALIBRATION_LEVELS,
) -> Dict[str, object]:
    """Summaries of the variance decomposition plus CRPS, coverage and ECE.

    Student-t predictives (EDR, EDR-ELBO) use the Monte Carlo metrics with
    ``mc_metric_samples`` samples; Gaussian predictives use exact expressions.
    """
    result: Dict[str, object] = {}
    for prefix, key in (
        ("epistemic", "epistemic_var"),
        ("aleatoric", "aleatoric_var"),
        ("predictive", "predictive_var"),
    ):
        var = np.maximum(np.asarray(pred[key]).reshape(-1), 1e-8)
        std = np.sqrt(var)
        result[f"{prefix}_var_mean"] = float(np.mean(var))
        result[f"{prefix}_var_median"] = float(np.median(var))
        result[f"{prefix}_std_mean"] = float(np.mean(std))
        result[f"{prefix}_std_median"] = float(np.median(std))

    if "student_df" in pred and "student_scale" in pred:
        result.update(sample_interval_and_crps_metrics(pred, num_samples=mc_metric_samples, coverages=coverages))
        return result

    result["crps"] = gaussian_crps(pred["y_true"], pred["y_pred"], pred["predictive_var"])
    result.update(normal_interval_metrics(pred["y_true"], pred["y_pred"], pred["predictive_var"], coverages=coverages))
    return result


__all__ = [
    "CALIBRATION_LEVELS",
    "build_predictive_distribution",
    "gaussian_crps",
    "gaussian_mixture_nll",
    "gaussian_nll",
    "normal_interval_metrics",
    "regression_metrics",
    "sample_interval_and_crps_metrics",
    "uncertainty_metrics",
]
