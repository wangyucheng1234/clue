"""Rebuild a trained model and its target scaler from a checkpoint.

Checkpoints written by ``train_clue.py`` and ``train_baseline.py`` hold the
model ``state_dict`` and the full run configuration. The configuration tells
the two apart: CLUE runs have a ``variant`` key, baseline runs a ``method`` key.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn

from .data.utkface import StandardScaler1D
from .models import BackboneBBBRegressor, BackboneGaussianRegressor, ResNetCLUE, ResNetDER
from .utils import normalize_baseline_method


def default_device() -> str:
    """``"cuda"`` if a GPU is available, otherwise ``"cpu"``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_scaler(mean: float, std: float) -> StandardScaler1D:
    """Recreate the training-split target scaler stored in a checkpoint."""
    scaler = StandardScaler1D()
    scaler.mean_ = float(mean)
    scaler.std_ = float(std)
    return scaler


def load_model(
    checkpoint: Dict[str, object],
    device: str,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Instantiate the network described by ``checkpoint["config"]`` and load its weights.

    Returns ``(model, config)``, with the model in eval mode on ``device``. For
    baselines, ``config["method"]`` is normalised to its canonical identifier.
    """
    config = dict(checkpoint["config"])

    if "variant" in config:
        model = ResNetCLUE(
            variant=str(config["variant"]),
            architecture=str(config["architecture"]),
            pretrained=bool(config.get("pretrained", True)),
            hidden_dim=int(config.get("hidden_dim", 256)),
            proj_dim=int(config.get("proj_dim", 256)),
            dropout=float(config.get("dropout", 0.0)),
            l2_normalize_features=True,
        )
    elif "method" in config:
        method = normalize_baseline_method(str(config["method"]))
        config["method"] = method
        if method in {"der", "der_elbo"}:
            model = ResNetDER(
                architecture=str(config["architecture"]),
                pretrained=bool(config.get("pretrained", True)),
                hidden_dim=int(config.get("hidden_dim", 256)),
                dropout=float(config.get("dropout", 0.1)),
            )
        elif method == "mc_dropout":
            model = BackboneGaussianRegressor(
                architecture=str(config["architecture"]),
                pretrained=bool(config.get("pretrained", True)),
                hidden_dim=int(config.get("hidden_dim", 256)),
                dropout=float(config.get("dropout", 0.1)),
            )
        elif method == "bbb":
            model = BackboneBBBRegressor(
                architecture=str(config["architecture"]),
                pretrained=bool(config.get("pretrained", True)),
                hidden_dim=int(config.get("hidden_dim", 256)),
                prior_std=float(config.get("bbb_prior_std", 1.0)),
                init_rho=float(config.get("bbb_init_rho", -5.0)),
            )
        else:
            raise ValueError(f"Unsupported baseline method in checkpoint config: {method}")
    else:
        raise ValueError("Checkpoint config does not look like a CLUE or supported baseline run.")

    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, config


__all__ = ["build_scaler", "default_device", "load_model"]
