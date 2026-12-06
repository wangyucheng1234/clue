"""Deep evidential regression (EDR / EDR-ELBO baselines).

The network outputs the four parameters of a Normal-Inverse-Gamma (NIG)
distribution, NIG(mu, v, alpha, beta), over the Gaussian likelihood's mean and
variance. Integrating out the NIG gives a Student-t predictive (Amini et al., 2020).

* EDR (``der``) is trained with :func:`evidential_regression_loss`: the NIG
  marginal NLL plus the evidence regulariser ``|y - mu| * (2v + alpha)``.
* EDR-ELBO (``der_elbo``) is trained with :func:`evidential_regression_elbo_loss`:
  the same NLL plus a second, ELBO-style regularisation term.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .backbones import ImageNetInputNormalization, build_backbone


class NormalInvGammaHead(nn.Module):
    """Linear layer mapping features to NIG parameters ``(mu, v, alpha, beta)``.

    Softplus links keep ``v > 0``, ``alpha > 1`` and ``beta > 0``.
    """

    def __init__(self, in_features: int, out_features: int = 1) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, out_features * 4)

    def forward(self, x: torch.Tensor):
        out = self.fc(x)
        mu, logv, loga, logb = torch.chunk(out, 4, dim=-1)
        v = F.softplus(logv) + 1e-6
        alpha = F.softplus(loga) + 1.0 + 1e-6
        beta = F.softplus(logb) + 1e-6
        return mu, v, alpha, beta


class ResNetDER(ImageNetInputNormalization, nn.Module):
    """Evidential regression model with a configurable image backbone.

    The architecture is ``encoder -> Linear -> ReLU -> Dropout -> NormalInvGammaHead``.
    The input is an image batch in [0, 1]; ImageNet normalisation happens inside.
    """

    def __init__(
        self,
        architecture: str = "resnet18",
        pretrained: bool = True,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.encoder, in_dim = build_backbone(architecture=architecture, pretrained=pretrained)

        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            NormalInvGammaHead(hidden_dim, 1),
        )

        self._register_imagenet_normalization()

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._normalize(x)
        feat = self.encoder(x)
        feat = torch.flatten(feat, 1)
        return feat

    def forward(self, x: torch.Tensor):
        """Return the NIG parameters ``(mu, v, alpha, beta)``, each of shape ``[batch, 1]``."""
        feat = self.extract_features(x)
        return self.head(feat)


def _nig_negative_log_likelihood(mu, v, alpha, beta, y: torch.Tensor) -> torch.Tensor:
    """Batch-mean negative log marginal likelihood of ``y`` under NIG(mu, v, alpha, beta).

    This is the Student-t NLL of Amini et al. (2020), Eq. 8, with
    ``Omega = 2 * beta * (1 + v)``.
    """
    two_b_lambda = 2.0 * beta * (1.0 + v)
    return (
        0.5 * torch.log(torch.tensor(math.pi, device=y.device, dtype=y.dtype) / v)
        - alpha * torch.log(two_b_lambda)
        + (alpha + 0.5) * torch.log(v * (y - mu).pow(2) + two_b_lambda)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    ).mean()


def evidential_regression_loss(pred, y: torch.Tensor, lamb: float = 1e-3) -> torch.Tensor:
    """EDR objective: NIG NLL plus ``lamb`` times the evidence regulariser ``|y - mu| * (2v + alpha)``."""
    mu, v, alpha, beta = pred
    nll = _nig_negative_log_likelihood(mu, v, alpha, beta, y)
    error = torch.abs(y - mu)
    evidence = 2.0 * v + alpha
    reg = (error * evidence).mean()
    return nll + lamb * reg


def evidential_regression_elbo_loss(pred, y: torch.Tensor, lamb: float = 1e-3) -> torch.Tensor:
    """EDR-ELBO objective: NIG NLL plus ``lamb`` times an ELBO-style regularisation term."""
    mu, v, alpha, beta = pred
    nll = _nig_negative_log_likelihood(mu, v, alpha, beta, y)
    kl = (
        -0.5 * torch.log(v)
        + alpha * torch.log(beta)
        - torch.lgamma(alpha)
        + torch.lgamma(alpha + 0.5)
        - (alpha + 0.5)
        + (alpha + 0.5) * (v * (y - mu).pow(2) + 2.0 * beta * (1.0 + v)) / (2.0 * beta * (1.0 + v))
    ).mean()
    return nll + lamb * kl


__all__ = [
    "NormalInvGammaHead",
    "ResNetDER",
    "evidential_regression_loss",
    "evidential_regression_elbo_loss",
]
