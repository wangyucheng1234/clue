"""CLUE training objectives for image regression (Sections 2.2-2.4, Appendix C.1).

Both functions return a minibatch estimate of the CLUE evidence lower bound
(the negative of Eq. (15)); ``train_clue.py`` minimises ``-elbo``.

Correspondence between the code and the paper
---------------------------------------------
=====================================  ===============================================
Code                                   Paper
=====================================  ===============================================
``anchor_imgs`` (K images)             query inputs x_* ~ p(x_*), the Gaussian-smoothed
                                       empirical distribution of Eq. (2); K = query
                                       minibatch size (``n_anchors``)
``anchor_severity``                    sigma_data, the query smoothing scale
``xb``, ``yb`` (B images)              observation minibatch I in Eq. (15)
``dataset_size``                       N, the number of training images
``mu_a``, ``var_a``                    f_hat(x_*), tau^2(x_*): amortised posterior q(f_*)
``rho`` ([K, B])                       a_i(x_*) = k_f(x_i, x_*) / k_f(x_*, x_*)
``cond_var`` ([K, B])                  c_i(x_*) = k_f(x_i, x_i) - k_f(x_i, x_*)^2 / k_f(x_*, x_*)
``sigma_f2``                           kernel amplitude k_f(x, x) (CLUE; CLUE-H uses
                                       ``prior_var`` and ``logsigma_prior_var``)
``ell``, ``ell_mu``, ``ell_sigma``     RBF lengthscales of the kernels
``prior_mean``, ``prior_var``          prior marginal p(f_*)
``loglik`` ([K, B])                    expected log message E_q[log m_i(f_*)], Eq. (7)
``data_term``                          (N / B) * sum_i E_q[log m_i], averaged over queries
``kl_term``                            KL(q(z_*) || p(z_*)), averaged over queries
=====================================  ===============================================

The kernel is an RBF kernel on the L2-normalised projector features of the
network (``ResNetCLUE.extract_features``); features enter the kernel detached
from the computation graph.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import nn

from .models.resnet_clue import rbf_rho_features, sample_anchor_images


def kl_normal_diag(mean: torch.Tensor, var: torch.Tensor, prior_mean: float, prior_var: float) -> torch.Tensor:
    """Element-wise KL( N(mean, var) || N(prior_mean, prior_var) )."""
    pm = torch.as_tensor(prior_mean, dtype=mean.dtype, device=mean.device)
    pv = torch.as_tensor(prior_var, dtype=mean.dtype, device=mean.device)
    var = var.clamp_min(1e-8)
    return 0.5 * ((var + (mean - pm).pow(2)) / pv - 1.0 + torch.log(pv) - torch.log(var))


def clue_elbo_fixed_noise(
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    n_anchors: int,
    dataset_size: int,
    ell: float,
    sigma_obs: float,
    sigma_f2: float,
    prior_mean: float,
    prior_var: float,
    anchor_severity: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """CLUE ELBO with known homoscedastic noise (Algorithm 1).

    The expected log message has the closed form of Eq. (7):
    E_q[log m_i] = -0.5 * [ ((y_i - a_i f_hat)^2 + a_i^2 tau^2) / r_i + log(2 pi r_i) ],
    with r_i = c_i + sigma_obs^2.

    Returns the ELBO and a dictionary of scalar diagnostics.
    """
    batch_size = xb.shape[0]
    device = xb.device

    # Query inputs x_*: perturbed copies of the minibatch, subsampled to n_anchors.
    anchor_imgs = sample_anchor_images(xb, severity=anchor_severity)
    if anchor_imgs.shape[0] > n_anchors:
        keep = torch.randperm(anchor_imgs.shape[0], device=device)[:n_anchors]
        anchor_imgs = anchor_imgs[keep]

    # Amortised posterior q(f_*) = N(mu_a, var_a) at the queries; kernel features.
    mu_a, var_a, feat_a = model(anchor_imgs, return_features=True)
    feat_b = model.extract_features(xb)

    m_a = mu_a.squeeze(-1)  # [K]
    v_a = var_a.squeeze(-1)  # [K]
    rho = rbf_rho_features(feat_a.detach(), feat_b.detach(), ell=ell)  # a_i(x_*), [K, B]

    # Conditional prior f_i | f_* ~ N(a_i f_*, c_i) and message variance r_i.
    cond_var = sigma_f2 * (1.0 - rho.pow(2))
    cond_var = cond_var.clamp_min(1e-8)
    var_y = cond_var + sigma_obs ** 2

    y_vec = yb.squeeze(-1)
    y_exp = y_vec.unsqueeze(0)  # [1, B]
    m_exp = m_a.unsqueeze(1)  # [K, 1]
    v_exp = v_a.unsqueeze(1)  # [K, 1]

    # Expected log message, Eq. (7).
    resid2 = (y_exp - rho * m_exp).pow(2) + rho.pow(2) * v_exp
    loglik = -0.5 * torch.log(2.0 * math.pi * var_y) - 0.5 * resid2 / var_y  # [K, B]

    # Rescale the minibatch sum to the full dataset and average over queries.
    data_term = (dataset_size / batch_size) * (loglik.sum() / max(1, anchor_imgs.shape[0]))

    kl_term = kl_normal_diag(m_a, v_a, prior_mean=prior_mean, prior_var=prior_var).mean()
    elbo = data_term - kl_term
    return elbo, {
        "data_term": float(data_term.detach().item()),
        "kl_term": float(kl_term.detach().item()),
        "mean_anchor_var": float(v_a.mean().detach().item()),
        "mean_rho": float(rho.mean().detach().item()),
    }


def clue_elbo_variable_noise(
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    n_anchors: int,
    dataset_size: int,
    ell_mu: float,
    ell_sigma: float,
    prior_mean: float,
    prior_var: float,
    logsigma_prior_mean: float,
    logsigma_prior_var: float,
    anchor_severity: float,
    mc_samples: int,
    kl_sigma_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """CLUE-H ELBO with unknown heteroscedastic noise (Section 2.4, Algorithm 2).

    The query latent is (f_*, log sigma_*), with independent Gaussian posteriors
    and independent RBF kernels for the mean (``ell_mu``) and the log noise
    standard deviation (``ell_sigma``). The message is estimated by Monte Carlo
    with S = ``mc_samples`` samples. Each sample draws (f_*, log sigma_*) from q
    by reparameterisation and then (f_i, log sigma_i) from the conditional
    priors. The logarithm is applied after averaging over the S samples, so the
    estimate of log m_i is biased for finite S (Section 2.4). The prior
    variances ``prior_var`` and ``logsigma_prior_var`` also act as the kernel
    amplitudes of the two conditional priors. The KL term on log sigma is
    weighted by ``kl_sigma_weight``.

    Returns the ELBO and a dictionary of scalar diagnostics.
    """
    batch_size = xb.shape[0]
    device = xb.device

    # Query inputs x_*: perturbed copies of the minibatch, subsampled to n_anchors.
    anchor_imgs = sample_anchor_images(xb, severity=anchor_severity)
    if anchor_imgs.shape[0] > n_anchors:
        keep = torch.randperm(anchor_imgs.shape[0], device=device)[:n_anchors]
        anchor_imgs = anchor_imgs[keep]

    # q(f_*) = N(mu_a, var_a) and q(log sigma_*) = N(mu_b, var_b) at the queries.
    mu_a, var_a, mu_b, var_b, feat_a = model(anchor_imgs, return_features=True)
    feat_b = model.extract_features(xb)

    rho_mu = rbf_rho_features(feat_a.detach(), feat_b.detach(), ell=ell_mu)  # [K, B]
    rho_sigma = rbf_rho_features(feat_a.detach(), feat_b.detach(), ell=ell_sigma)  # [K, B]

    mu_a = mu_a.squeeze(-1)
    var_a = var_a.squeeze(-1).clamp_min(1e-8)
    mu_b = mu_b.squeeze(-1)
    var_b = var_b.squeeze(-1).clamp_min(1e-8)

    # Reparameterised samples of the query latents, [K, S].
    eps_mu = torch.randn((mu_a.shape[0], mc_samples), device=device, dtype=mu_a.dtype)
    eps_sigma = torch.randn((mu_b.shape[0], mc_samples), device=device, dtype=mu_b.dtype)
    f_anchor = mu_a.unsqueeze(-1) + eps_mu * torch.sqrt(var_a).unsqueeze(-1)               # [K,S]
    logs_anchor = mu_b.unsqueeze(-1) + eps_sigma * torch.sqrt(var_b).unsqueeze(-1)         # [K,S]

    # Conditional priors of the observation latents given the query latents.
    cond_mu_mean = rho_mu.unsqueeze(-1) * f_anchor.unsqueeze(1)                              # [K,B,S]
    cond_mu_var = (prior_var * (1.0 - rho_mu.pow(2))).clamp_min(1e-8).unsqueeze(-1)         # [K,B,1]

    cond_logs_mean = rho_sigma.unsqueeze(-1) * logs_anchor.unsqueeze(1)                      # [K,B,S]
    cond_logs_var = (logsigma_prior_var * (1.0 - rho_sigma.pow(2))).clamp_min(1e-8).unsqueeze(-1)

    eps_cond_mu = torch.randn_like(cond_mu_mean)
    eps_cond_logs = torch.randn_like(cond_logs_mean)
    mu_samples = cond_mu_mean + eps_cond_mu * torch.sqrt(cond_mu_var)
    logsigma_samples = cond_logs_mean + eps_cond_logs * torch.sqrt(cond_logs_var)

    # Monte Carlo estimate of log m_i: log of the sample mean of p(y_i | f_i, sigma_i).
    y = yb.squeeze(-1).unsqueeze(0).unsqueeze(-1)                                            # [1,B,1]
    var_y = torch.exp(2.0 * logsigma_samples).clamp_min(1e-8)
    sq = (y - mu_samples).pow(2)
    logp = -0.5 * math.log(2.0 * math.pi) - logsigma_samples - 0.5 * sq / var_y             # [K,B,S]
    log_mix = torch.logsumexp(logp, dim=-1) - math.log(mc_samples)                           # [K,B]
    data_term = (dataset_size / batch_size) * (log_mix.sum() / max(1, anchor_imgs.shape[0]))

    kl_mu = kl_normal_diag(mu_a, var_a, prior_mean=prior_mean, prior_var=prior_var).mean()
    kl_sigma = kl_normal_diag(
        mu_b,
        var_b,
        prior_mean=logsigma_prior_mean,
        prior_var=logsigma_prior_var,
    ).mean()
    kl_term = kl_mu + kl_sigma_weight * kl_sigma
    elbo = data_term - kl_term
    return elbo, {
        "data_term": float(data_term.detach().item()),
        "kl_mu": float(kl_mu.detach().item()),
        "kl_sigma": float(kl_sigma.detach().item()),
        "mean_mu_rho": float(rho_mu.mean().detach().item()),
        "mean_sigma_rho": float(rho_sigma.mean().detach().item()),
        "mean_mu_var": float(var_a.mean().detach().item()),
        "mean_logsigma_var": float(var_b.mean().detach().item()),
    }


__all__ = ["clue_elbo_fixed_noise", "clue_elbo_variable_noise", "kl_normal_diag"]
