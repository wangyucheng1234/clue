#!/usr/bin/env python3
"""Train a baseline uncertainty model on UTKFace age regression.

``--method`` selects the baseline (paper name in brackets):

* ``der`` [EDR]: deep evidential regression (Amini et al., 2020);
* ``der_elbo`` [EDR-ELBO]: evidential regression with an ELBO-style regulariser;
* ``mc_dropout`` [MC Dropout]: heteroscedastic Gaussian regressor with test-time dropout;
* ``bbb`` [MFVI-BNN]: Bayes-by-Backprop regression head on a deterministic encoder.

All baselines use the same backbones, data pipeline, target standardisation
and validation metrics as ``train_clue.py``. The files written to
``--output-dir`` are also the same: ``config.json``, ``split_manifest.json``,
``history.json``, ``last.pt`` and ``best.pt``.
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import torch
from torch import nn
from tqdm import tqdm

from clue_utkface.data import build_train_val_loaders
from clue_utkface.metrics import regression_metrics
from clue_utkface.models import (
    AVAILABLE_ARCHITECTURES,
    BackboneBBBRegressor,
    BackboneGaussianRegressor,
    ResNetDER,
    evidential_regression_elbo_loss,
    evidential_regression_loss,
    gaussian_nll_loss,
    normalize_architecture,
)
from clue_utkface.prediction import predict_der, predict_sampled_gaussian
from clue_utkface.utils import (
    AVAILABLE_BASELINE_METHODS,
    VALID_SELECTION_METRICS,
    normalize_baseline_method,
    save_json,
    select_metric,
    set_seed,
    synchronize_if_cuda,
)


@dataclass
class BaselineConfig:
    """All settings of a baseline training run; saved as ``config.json`` and in every checkpoint.

    The defaults are the command-line defaults of :func:`parse_args`.

    * ``lamb``: regulariser weight (EDR, EDR-ELBO);
    * ``dropout``: dropout rate of the head (EDR, MC Dropout);
    * ``eval_samples``: predictive samples for validation (MC Dropout, MFVI-BNN);
    * ``train_samples``, ``kl_weight``, ``bbb_prior_std``, ``bbb_init_rho``: MFVI-BNN only.
    """

    data_root: str
    output_dir: str
    packed_data: str | None = None
    method: str = "der"
    architecture: str = "resnet18"
    seed: int = 0
    split_seed: int = 0
    img_size: int = 224
    batch_size: int = 512
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 8
    val_ratio: float = 0.1
    split_manifest: str | None = None
    selection_metric: str = "val_rmse"
    pretrained: bool = True
    hidden_dim: int = 256
    dropout: float = 0.0
    lamb: float = 1e-3
    eval_samples: int = 30
    train_samples: int = 1
    kl_weight: float = 1.0
    bbb_prior_std: float = 1.0
    bbb_init_rho: float = -5.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(cfg: BaselineConfig) -> nn.Module:
    """Instantiate the network for ``cfg.method``."""
    if cfg.method in {"der", "der_elbo"}:
        return ResNetDER(
            architecture=cfg.architecture,
            pretrained=cfg.pretrained,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        )

    if cfg.method == "mc_dropout":
        return BackboneGaussianRegressor(
            architecture=cfg.architecture,
            pretrained=cfg.pretrained,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        )

    if cfg.method == "bbb":
        return BackboneBBBRegressor(
            architecture=cfg.architecture,
            pretrained=cfg.pretrained,
            hidden_dim=cfg.hidden_dim,
            prior_std=cfg.bbb_prior_std,
            init_rho=cfg.bbb_init_rho,
        )

    raise ValueError(f"Unsupported baseline method: {cfg.method}")


def baseline_loss(
    cfg: BaselineConfig,
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    dataset_size: int,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, str]]:
    """Return ``(loss, stats, progress_bar_postfix)`` for one training step.

    * EDR / EDR-ELBO: the evidential loss with weight ``cfg.lamb``.
    * MC Dropout: Gaussian NLL.
    * MFVI-BNN: Gaussian NLL averaged over ``cfg.train_samples`` weight samples,
      plus ``cfg.kl_weight * KL / N``. ``stats`` then holds the two terms.
    """
    stats: Dict[str, float] = {}
    if cfg.method in {"der", "der_elbo"}:
        loss_fn = evidential_regression_loss if cfg.method == "der" else evidential_regression_elbo_loss
        pred = model(xb)
        loss = loss_fn(pred, yb, lamb=cfg.lamb)
        postfix = {"loss": f"{loss.item():.3f}"}
    elif cfg.method == "mc_dropout":
        mean, var = model(xb)
        loss = gaussian_nll_loss(mean, yb, var)
        postfix = {"loss": f"{loss.item():.3f}"}
    else:
        data_loss = 0.0
        for _ in range(cfg.train_samples):
            mean, var = model(xb, sample=True)
            data_loss = data_loss + gaussian_nll_loss(mean, yb, var)
        data_loss = data_loss / cfg.train_samples
        kl_term = model.kl_divergence() / max(1, dataset_size)
        loss = data_loss + cfg.kl_weight * kl_term
        stats["train_data_loss"] = float(data_loss.item())
        stats["train_kl"] = float(kl_term.item())
        postfix = {"loss": f"{loss.item():.3f}", "kl": f"{kl_term.item():.3f}"}
    return loss, stats, postfix


def train(cfg: BaselineConfig) -> None:
    """Train ``cfg.method``, writing all artefacts to ``cfg.output_dir``."""
    cfg.method = normalize_baseline_method(cfg.method)
    if cfg.method not in AVAILABLE_BASELINE_METHODS:
        raise ValueError(f"method must be one of {AVAILABLE_BASELINE_METHODS}")
    if cfg.selection_metric not in VALID_SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {VALID_SELECTION_METRICS}")
    if cfg.eval_samples <= 0:
        raise ValueError("eval_samples must be positive")
    if cfg.train_samples <= 0:
        raise ValueError("train_samples must be positive")
    if cfg.bbb_prior_std <= 0:
        raise ValueError("bbb_prior_std must be positive")

    os.makedirs(cfg.output_dir, exist_ok=True)
    set_seed(cfg.seed)
    save_json(os.path.join(cfg.output_dir, "config.json"), asdict(cfg))

    train_ds, val_ds, train_loader, val_loader, scaler, split_manifest = build_train_val_loaders(
        cfg, source="generated_in_train_baseline"
    )
    save_json(os.path.join(cfg.output_dir, "split_manifest.json"), split_manifest)
    print(
        f"using split sizes: train={len(train_ds)} val={len(val_ds)} "
        f"test={len(split_manifest.get('test_files', []))}"
    )
    if cfg.method == "bbb" and cfg.weight_decay > 0:
        print("note: BBB already has KL regularization; consider tuning with --weight-decay 0.0 as well.")

    model = build_model(cfg).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: List[Dict[str, float]] = []
    best_metric_value = float("inf")
    best_epoch = -1

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running: Dict[str, float] = {"train_loss": 0.0}
        steps = 0

        synchronize_if_cuda(cfg.device)
        train_start = time.perf_counter()
        prog = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
        for xb, yb in prog:
            xb = xb.to(cfg.device, non_blocking=True)
            yb = yb.to(cfg.device, non_blocking=True)

            loss, stats, postfix = baseline_loss(cfg, model, xb, yb, dataset_size=len(train_ds))
            for key, value in stats.items():
                running[key] = running.get(key, 0.0) + value

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            steps += 1
            running["train_loss"] += float(loss.item())
            prog.set_postfix(postfix)
        synchronize_if_cuda(cfg.device)
        train_time_sec = time.perf_counter() - train_start

        # Validation: RMSE / MAE of the predictive mean and the method's own predictive NLL.
        if cfg.method in {"der", "der_elbo"}:
            pred = predict_der(model, val_loader, scaler, cfg.device)
        else:
            pred = predict_sampled_gaussian(
                model=model,
                loader=val_loader,
                scaler=scaler,
                device=cfg.device,
                num_samples=cfg.eval_samples,
                use_mc_dropout=cfg.method == "mc_dropout",
            )

        val_basic = regression_metrics(pred["y_true"], pred["y_pred"])

        record: Dict[str, float] = {
            "epoch": epoch,
            "train_loss": running["train_loss"] / max(1, steps),
            "train_time_sec": train_time_sec,
            "val_rmse": val_basic["rmse"],
            "val_mae": val_basic["mae"],
            "val_nll": float(pred["nll"]),
        }
        for key, value in running.items():
            if key != "train_loss":
                record[key] = value / max(1, steps)

        history.append(record)
        save_json(os.path.join(cfg.output_dir, "history.json"), history)

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_mean": scaler.mean_,
            "scaler_std": scaler.std_,
            "config": asdict(cfg),
            "metrics": record,
        }
        torch.save(ckpt, os.path.join(cfg.output_dir, "last.pt"))

        current_metric = select_metric(record, cfg.selection_metric)
        if current_metric < best_metric_value:
            best_metric_value = current_metric
            best_epoch = epoch
            torch.save(ckpt, os.path.join(cfg.output_dir, "best.pt"))

        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={record['train_loss']:.4f} "
            f"train_time={record['train_time_sec']:.2f}s "
            f"val_rmse={record['val_rmse']:.4f} "
            f"val_mae={record['val_mae']:.4f} "
            f"val_nll={record['val_nll']:.4f}"
        )

    print(f"best validation {cfg.selection_metric}: {best_metric_value:.4f} at epoch {best_epoch}")
    print(f"artifacts written to: {cfg.output_dir}")


def parse_args() -> BaselineConfig:
    """Parse the command line into a :class:`BaselineConfig`."""
    p = argparse.ArgumentParser(description="Train baseline uncertainty models on UTKFace age regression")
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument(
        "--packed-data",
        type=str,
        default=BaselineConfig.packed_data,
        help="Optional SQLite dataset created by pack_utkface.py. Splits still use UTKFace filenames.",
    )
    p.add_argument(
        "--method",
        type=normalize_baseline_method,
        default=BaselineConfig.method,
        choices=AVAILABLE_BASELINE_METHODS,
        help="Baseline to train: der, der_elbo, mc_dropout, or bbb.",
    )
    p.add_argument(
        "--architecture",
        type=normalize_architecture,
        default=BaselineConfig.architecture,
        choices=AVAILABLE_ARCHITECTURES,
        help="Backbone to use: resnet18, cnn3, cnn4, vgg11, vgg13, or vgg16.",
    )
    p.add_argument("--seed", type=int, default=BaselineConfig.seed)
    p.add_argument("--split-seed", type=int, default=BaselineConfig.split_seed)
    p.add_argument("--img-size", type=int, default=BaselineConfig.img_size)
    p.add_argument("--batch-size", type=int, default=BaselineConfig.batch_size)
    p.add_argument("--epochs", type=int, default=BaselineConfig.epochs)
    p.add_argument("--lr", type=float, default=BaselineConfig.lr)
    p.add_argument("--weight-decay", type=float, default=BaselineConfig.weight_decay)
    p.add_argument("--num-workers", type=int, default=BaselineConfig.num_workers)
    p.add_argument("--val-ratio", type=float, default=BaselineConfig.val_ratio)
    p.add_argument(
        "--split-manifest",
        type=str,
        default=BaselineConfig.split_manifest,
        help="JSON split file (e.g. splits/utkface_seed0.json). If omitted, a train/val split is generated.",
    )
    p.add_argument(
        "--selection-metric",
        type=str,
        default=BaselineConfig.selection_metric,
        choices=VALID_SELECTION_METRICS,
        help="Metric used to decide which epoch becomes best.pt.",
    )
    p.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=BaselineConfig.pretrained,
        help="Initialise the backbone with ImageNet weights.",
    )
    p.add_argument("--hidden-dim", type=int, default=BaselineConfig.hidden_dim)
    p.add_argument(
        "--dropout", type=float, default=BaselineConfig.dropout, help="Head dropout rate (EDR, EDR-ELBO, MC Dropout)."
    )
    p.add_argument(
        "--lamb", type=float, default=BaselineConfig.lamb, help="Regulariser weight lambda (EDR, EDR-ELBO)."
    )
    p.add_argument(
        "--eval-samples",
        type=int,
        default=BaselineConfig.eval_samples,
        help="Predictive samples for MC Dropout and BBB validation.",
    )
    p.add_argument(
        "--train-samples",
        type=int,
        default=BaselineConfig.train_samples,
        help="Posterior samples per minibatch for BBB training.",
    )
    p.add_argument("--kl-weight", type=float, default=BaselineConfig.kl_weight, help="Multiplier on the BBB KL term.")
    p.add_argument(
        "--bbb-prior-std",
        type=float,
        default=BaselineConfig.bbb_prior_std,
        help="Std of the N(0, s^2) weight prior (BBB).",
    )
    p.add_argument(
        "--bbb-init-rho",
        type=float,
        default=BaselineConfig.bbb_init_rho,
        help="Initial rho of the posterior std softplus(rho) (BBB).",
    )
    p.add_argument("--device", type=str, default=BaselineConfig.device)
    args = p.parse_args()
    return BaselineConfig(**vars(args))


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
