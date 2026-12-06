"""Small helpers shared by the training, evaluation and timing scripts."""

from __future__ import annotations

import json
import random
from typing import Dict

import numpy as np
import torch

# Metrics that may be used to select ``best.pt`` (lower is better for all three).
VALID_SELECTION_METRICS = ("val_rmse", "val_mae", "val_nll")

# Baseline identifiers accepted by ``train_baseline.py --method``.
AVAILABLE_BASELINE_METHODS = ("der", "der_elbo", "mc_dropout", "bbb")

_METHOD_ALIASES = {
    "bayes_by_backprop": "bbb",
    "bayes-by-backprop": "bbb",
    "mcdropout": "mc_dropout",
    "mc-dropout": "mc_dropout",
}


def normalize_baseline_method(method: str) -> str:
    """Map a user-supplied baseline name (e.g. ``"mc-dropout"``) to its canonical identifier."""
    key = method.strip().lower()
    return _METHOD_ALIASES.get(key, key)


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch (CPU and CUDA) random number generators."""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize_if_cuda(device: str) -> None:
    """Block until queued CUDA work has finished, so wall-clock timings are accurate."""
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()


def save_json(path: str, obj) -> None:
    """Write ``obj`` to ``path`` as indented JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def select_metric(record: Dict[str, object], metric_name: str) -> float:
    """Return the model-selection metric ``metric_name`` from an epoch record."""
    if metric_name not in VALID_SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {VALID_SELECTION_METRICS}")
    if metric_name not in record:
        raise KeyError(f"Metric '{metric_name}' was not found in the training record.")
    return float(record[metric_name])


__all__ = [
    "AVAILABLE_BASELINE_METHODS",
    "VALID_SELECTION_METRICS",
    "normalize_baseline_method",
    "save_json",
    "select_metric",
    "set_seed",
    "synchronize_if_cuda",
]
