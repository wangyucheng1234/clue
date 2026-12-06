#!/usr/bin/env python3
"""Train CLUE (``--variant fixed_noise``) or CLUE-H (``--variant variable_noise``) on UTKFace.

Training has up to two stages:

1. Optional supervised warm-up (``--pretrain-epochs``): the whole network is
   trained with a Gaussian NLL on the predictive mean and variance.
2. CLUE training (``--epochs``): the negative CLUE evidence lower bound is
   minimised (:mod:`clue_utkface.objectives`). After a warm-up, only
   ``shared_head`` and ``out`` are trained and the encoder and projector stay
   frozen; without a warm-up, the whole network is trained.

Targets are standardised with the training-split mean and standard deviation.
After every epoch, RMSE, MAE and Gaussian NLL are computed on the validation
split in years. ``best.pt`` keeps the epoch with the lowest
``--selection-metric``.

Files written to ``--output-dir``:

* ``config.json``: the full :class:`TrainConfig`;
* ``split_manifest.json``: the train / validation (/ test) file lists;
* ``history.json``: one record per epoch;
* ``last.pt`` and ``best.pt``: checkpoints (``pretrain_last.pt`` and
  ``pretrain_best.pt`` are also written during the warm-up).
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from clue_utkface.data import StandardScaler1D, build_train_val_loaders
from clue_utkface.metrics import gaussian_nll, regression_metrics
from clue_utkface.models import (
    AVAILABLE_ARCHITECTURES,
    ResNetCLUE,
    gaussian_nll_loss,
    normalize_architecture,
)
from clue_utkface.objectives import clue_elbo_fixed_noise, clue_elbo_variable_noise
from clue_utkface.prediction import predict_fixed_noise, predict_variable_noise
from clue_utkface.utils import (
    VALID_SELECTION_METRICS,
    save_json,
    select_metric,
    set_seed,
    synchronize_if_cuda,
)


@dataclass
class TrainConfig:
    """All settings of a CLUE training run; saved as ``config.json`` and in every checkpoint.

    The defaults are the command-line defaults of :func:`parse_args`. Variances,
    ``sigma_obs`` and the priors are on the standardised target scale.

    * ``sigma_obs``, ``sigma_f2``, ``ell``: CLUE (``fixed_noise``) only;
    * ``ell_mu``, ``ell_sigma``, ``logsigma_prior_*``, ``mc_samples`` and
      ``kl_sigma_weight``: CLUE-H (``variable_noise``) only;
    * ``n_anchors``: number of query images per step (sampled from the batch);
    * ``anchor_severity``: pixel-noise standard deviation used to draw query images.
    """

    data_root: str
    output_dir: str
    packed_data: str | None = None
    variant: str = "fixed_noise"
    architecture: str = "resnet18"
    seed: int = 0
    split_seed: int = 0
    img_size: int = 224
    batch_size: int = 512
    epochs: int = 20
    pretrain_epochs: int = 0
    lr: float = 1e-3
    pretrain_lr: float | None = None
    weight_decay: float = 1e-4
    num_workers: int = 8
    val_ratio: float = 0.1
    split_manifest: str | None = None
    selection_metric: str = "val_rmse"
    pretrained: bool = True
    hidden_dim: int = 256
    proj_dim: int = 256
    dropout: float = 0.0
    n_anchors: int = 512
    ell: float = 0.01
    ell_mu: float = 0.01
    ell_sigma: float = 0.01
    sigma_obs: float = 0.15
    sigma_f2: float = 1.0
    prior_mean: float = 0.0
    prior_var: float = 1.0
    logsigma_prior_mean: float = 0.0
    logsigma_prior_var: float = 1.0
    anchor_severity: float = 0.0001
    mc_samples: int = 512
    kl_sigma_weight: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    """Set ``requires_grad`` on every parameter of ``module``."""
    for parameter in module.parameters():
        parameter.requires_grad = enabled


def enable_full_model_training(model: ResNetCLUE) -> None:
    set_requires_grad(model, True)


def enable_head_only_finetuning(model: ResNetCLUE) -> None:
    """Freeze the encoder and projector (the kernel features); train ``shared_head`` and ``out``."""
    set_requires_grad(model.encoder, False)
    set_requires_grad(model.projector, False)
    set_requires_grad(model.shared_head, True)
    set_requires_grad(model.out, True)


def set_model_mode_for_phase(model: ResNetCLUE, head_only: bool) -> None:
    """Put the model in training mode, keeping frozen modules in eval mode (BatchNorm, dropout)."""
    model.train()
    if head_only:
        # Keep the frozen feature extractor deterministic during head-only finetuning.
        model.encoder.eval()
        model.projector.eval()


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Adam over the parameters that currently require gradients."""
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not params:
        raise ValueError("No trainable parameters were found for the optimizer.")
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def supervised_pretrain_loss(
    cfg: TrainConfig,
    model: ResNetCLUE,
    xb: torch.Tensor,
    yb: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Warm-up loss: Gaussian NLL of ``yb`` under the model's predictive mean and variance.

    The predictive variance is ``var_f + sigma_obs**2`` for CLUE and
    ``var_f + E[sigma^2]`` for CLUE-H.
    """
    if cfg.variant == "fixed_noise":
        mu, var_f = model(xb)
        pred_var = var_f + cfg.sigma_obs ** 2
    else:
        mu, var_f, mu_logsigma, var_logsigma = model(xb)
        ale_var = torch.exp(2.0 * mu_logsigma + 2.0 * var_logsigma).clamp_min(1e-8)
        pred_var = var_f + ale_var

    loss = gaussian_nll_loss(mu, yb, pred_var)
    return loss, {
        "mean_pred_var": float(pred_var.mean().detach().item()),
    }


def clue_objective(
    cfg: TrainConfig,
    model: ResNetCLUE,
    xb: torch.Tensor,
    yb: torch.Tensor,
    dataset_size: int,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, str]]:
    """Return ``(elbo, stats, progress_bar_postfix)`` for one CLUE / CLUE-H training step."""
    if cfg.variant == "fixed_noise":
        elbo, stats = clue_elbo_fixed_noise(
            model=model,
            xb=xb,
            yb=yb,
            n_anchors=cfg.n_anchors,
            dataset_size=dataset_size,
            ell=cfg.ell,
            sigma_obs=cfg.sigma_obs,
            sigma_f2=cfg.sigma_f2,
            prior_mean=cfg.prior_mean,
            prior_var=cfg.prior_var,
            anchor_severity=cfg.anchor_severity,
        )
        postfix = {"loss": f"{-elbo.item():.3f}", "rho": f"{stats['mean_rho']:.3f}"}
    else:
        elbo, stats = clue_elbo_variable_noise(
            model=model,
            xb=xb,
            yb=yb,
            n_anchors=cfg.n_anchors,
            dataset_size=dataset_size,
            ell_mu=cfg.ell_mu,
            ell_sigma=cfg.ell_sigma,
            prior_mean=cfg.prior_mean,
            prior_var=cfg.prior_var,
            logsigma_prior_mean=cfg.logsigma_prior_mean,
            logsigma_prior_var=cfg.logsigma_prior_var,
            anchor_severity=cfg.anchor_severity,
            mc_samples=cfg.mc_samples,
            kl_sigma_weight=cfg.kl_sigma_weight,
        )
        postfix = {"loss": f"{-elbo.item():.3f}", "rho_mu": f"{stats['mean_mu_rho']:.3f}"}
    return elbo, stats, postfix


def evaluate_model(
    cfg: TrainConfig,
    model: nn.Module,
    loader: DataLoader,
    scaler: StandardScaler1D,
) -> Dict[str, object]:
    """Validation RMSE, MAE and Gaussian NLL, in years."""
    if cfg.variant == "fixed_noise":
        pred = predict_fixed_noise(model, loader, scaler, cfg.sigma_obs, cfg.device)
    else:
        pred = predict_variable_noise(model, loader, scaler, cfg.device)

    val_basic = regression_metrics(pred["y_true"], pred["y_pred"])
    val_nll = gaussian_nll(pred["y_true"], pred["y_pred"], pred["predictive_var"])
    return {
        "val_rmse": val_basic["rmse"],
        "val_mae": val_basic["mae"],
        "val_nll": val_nll,
    }


def build_epoch_record(
    stage: str,
    stage_epoch: int,
    global_epoch: int,
    running: Dict[str, float],
    steps: int,
    train_time_sec: float,
    eval_result: Dict[str, object],
) -> Dict[str, object]:
    """Build one ``history.json`` entry; running training statistics are averaged over steps."""
    record: Dict[str, object] = {
        "epoch": global_epoch,
        "stage": stage,
        "stage_epoch": stage_epoch,
        "train_loss": running["train_loss"] / max(1, steps),
        "train_time_sec": float(train_time_sec),
        "val_rmse": float(eval_result["val_rmse"]),
        "val_mae": float(eval_result["val_mae"]),
        "val_nll": float(eval_result["val_nll"]),
    }
    for key, value in running.items():
        if key != "train_loss":
            record[f"train_{key}"] = value / max(1, steps)
    return record


def build_checkpoint(
    cfg: TrainConfig,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: StandardScaler1D,
    record: Dict[str, object],
) -> Dict[str, object]:
    """Checkpoint contents; ``eval_checkpoint.py`` rebuilds the model from ``config``."""
    return {
        "epoch": int(record["epoch"]),
        "stage": record["stage"],
        "stage_epoch": int(record["stage_epoch"]),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_mean": scaler.mean_,
        "scaler_std": scaler.std_,
        "config": asdict(cfg),
        "metrics": record,
    }


def train(cfg: TrainConfig) -> None:
    """Run the optional warm-up and the CLUE stage, writing all artefacts to ``cfg.output_dir``."""
    if cfg.variant not in {"fixed_noise", "variable_noise"}:
        raise ValueError("variant must be 'fixed_noise' or 'variable_noise'")
    if cfg.selection_metric not in VALID_SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {VALID_SELECTION_METRICS}")
    if cfg.pretrain_epochs < 0:
        raise ValueError("pretrain_epochs must be non-negative")
    if cfg.epochs < 0:
        raise ValueError("epochs must be non-negative")
    if cfg.pretrain_epochs == 0 and cfg.epochs == 0:
        raise ValueError("At least one of pretrain_epochs or epochs must be positive.")

    os.makedirs(cfg.output_dir, exist_ok=True)
    set_seed(cfg.seed)
    save_json(os.path.join(cfg.output_dir, "config.json"), asdict(cfg))

    train_ds, val_ds, train_loader, val_loader, scaler, split_manifest = build_train_val_loaders(
        cfg, source="generated_in_train_clue"
    )
    save_json(os.path.join(cfg.output_dir, "split_manifest.json"), split_manifest)
    print(
        f"using split sizes: train={len(train_ds)} val={len(val_ds)} "
        f"test={len(split_manifest.get('test_files', []))}"
    )
    model = ResNetCLUE(
        variant=cfg.variant,
        architecture=cfg.architecture,
        pretrained=cfg.pretrained,
        hidden_dim=cfg.hidden_dim,
        proj_dim=cfg.proj_dim,
        dropout=cfg.dropout,
        l2_normalize_features=True,
    ).to(cfg.device)

    history: List[Dict[str, object]] = []
    best_metric_value = float("inf")
    best_epoch = -1

    if cfg.pretrain_epochs > 0:
        enable_full_model_training(model)
        pretrain_lr = cfg.pretrain_lr if cfg.pretrain_lr is not None else cfg.lr
        optimizer = build_optimizer(model, lr=pretrain_lr, weight_decay=cfg.weight_decay)
        total_params, trainable_params = count_parameters(model)
        print(
            f"starting supervised pretraining for {cfg.pretrain_epochs} epochs "
            f"(trainable_params={trainable_params}/{total_params}, lr={pretrain_lr:.3e})"
        )

        pretrain_best_metric = float("inf")
        pretrain_best_epoch = -1
        track_pretrain_as_main = cfg.epochs == 0

        for stage_epoch in range(1, cfg.pretrain_epochs + 1):
            global_epoch = len(history) + 1
            set_model_mode_for_phase(model, head_only=False)
            running: Dict[str, float] = {"train_loss": 0.0}
            steps = 0

            synchronize_if_cuda(cfg.device)
            train_start = time.perf_counter()
            prog = tqdm(train_loader, desc=f"pretrain {stage_epoch}/{cfg.pretrain_epochs}", leave=False)
            for xb, yb in prog:
                xb = xb.to(cfg.device, non_blocking=True)
                yb = yb.to(cfg.device, non_blocking=True)

                loss, stats = supervised_pretrain_loss(cfg, model, xb, yb)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                steps += 1
                running["train_loss"] += float(loss.item())
                for key, value in stats.items():
                    running[key] = running.get(key, 0.0) + float(value)
                prog.set_postfix({"loss": f"{loss.item():.3f}", "var": f"{stats['mean_pred_var']:.3f}"})
            synchronize_if_cuda(cfg.device)
            train_time_sec = time.perf_counter() - train_start

            eval_result = evaluate_model(cfg, model, val_loader, scaler)
            record = build_epoch_record(
                stage="pretrain",
                stage_epoch=stage_epoch,
                global_epoch=global_epoch,
                running=running,
                steps=steps,
                train_time_sec=train_time_sec,
                eval_result=eval_result,
            )

            history.append(record)
            save_json(os.path.join(cfg.output_dir, "history.json"), history)

            ckpt = build_checkpoint(cfg, model, optimizer, scaler, record)
            torch.save(ckpt, os.path.join(cfg.output_dir, "pretrain_last.pt"))
            torch.save(ckpt, os.path.join(cfg.output_dir, "last.pt"))

            current_metric = select_metric(record, cfg.selection_metric)
            if current_metric < pretrain_best_metric:
                pretrain_best_metric = current_metric
                pretrain_best_epoch = global_epoch
                torch.save(ckpt, os.path.join(cfg.output_dir, "pretrain_best.pt"))

            if track_pretrain_as_main and current_metric < best_metric_value:
                best_metric_value = current_metric
                best_epoch = global_epoch
                torch.save(ckpt, os.path.join(cfg.output_dir, "best.pt"))

            print(
                f"[pretrain epoch {stage_epoch:03d}] "
                f"train_loss={float(record['train_loss']):.4f} "
                f"train_time={float(record['train_time_sec']):.2f}s "
                f"val_rmse={float(record['val_rmse']):.4f} "
                f"val_mae={float(record['val_mae']):.4f} "
                f"val_nll={float(record['val_nll']):.4f}"
            )

        print(f"best pretrain validation {cfg.selection_metric}: {pretrain_best_metric:.4f} at epoch {pretrain_best_epoch}")

    if cfg.epochs > 0:
        head_only = cfg.pretrain_epochs > 0
        if head_only:
            enable_head_only_finetuning(model)
        else:
            enable_full_model_training(model)

        optimizer = build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
        total_params, trainable_params = count_parameters(model)
        phase_name = "head-only CLUE finetuning" if head_only else "full-model CLUE training"
        print(
            f"starting {phase_name} for {cfg.epochs} epochs "
            f"(trainable_params={trainable_params}/{total_params}, lr={cfg.lr:.3e})"
        )

        for stage_epoch in range(1, cfg.epochs + 1):
            global_epoch = len(history) + 1
            set_model_mode_for_phase(model, head_only=head_only)
            running: Dict[str, float] = {"train_loss": 0.0}
            steps = 0

            synchronize_if_cuda(cfg.device)
            train_start = time.perf_counter()
            prog = tqdm(train_loader, desc=f"clue {stage_epoch}/{cfg.epochs}", leave=False)
            for xb, yb in prog:
                xb = xb.to(cfg.device, non_blocking=True)
                yb = yb.to(cfg.device, non_blocking=True)

                elbo, stats, postfix = clue_objective(cfg, model, xb, yb, dataset_size=len(train_ds))
                loss = -elbo
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                steps += 1
                running["train_loss"] += float(loss.item())
                for key, value in stats.items():
                    running[key] = running.get(key, 0.0) + float(value)
                prog.set_postfix(postfix)
            synchronize_if_cuda(cfg.device)
            train_time_sec = time.perf_counter() - train_start

            eval_result = evaluate_model(cfg, model, val_loader, scaler)
            stage_name = "head_finetune" if head_only else "clue_train"
            record = build_epoch_record(
                stage=stage_name,
                stage_epoch=stage_epoch,
                global_epoch=global_epoch,
                running=running,
                steps=steps,
                train_time_sec=train_time_sec,
                eval_result=eval_result,
            )

            history.append(record)
            save_json(os.path.join(cfg.output_dir, "history.json"), history)

            ckpt = build_checkpoint(cfg, model, optimizer, scaler, record)
            torch.save(ckpt, os.path.join(cfg.output_dir, "last.pt"))

            current_metric = select_metric(record, cfg.selection_metric)
            if current_metric < best_metric_value:
                best_metric_value = current_metric
                best_epoch = global_epoch
                torch.save(ckpt, os.path.join(cfg.output_dir, "best.pt"))

            print(
                f"[clue epoch {stage_epoch:03d}] "
                f"train_loss={float(record['train_loss']):.4f} "
                f"train_time={float(record['train_time_sec']):.2f}s "
                f"val_rmse={float(record['val_rmse']):.4f} "
                f"val_mae={float(record['val_mae']):.4f} "
                f"val_nll={float(record['val_nll']):.4f}"
            )

    print(f"best validation {cfg.selection_metric}: {best_metric_value:.4f} at epoch {best_epoch}")
    print(f"artifacts written to: {cfg.output_dir}")


def parse_args() -> TrainConfig:
    """Parse the command line into a :class:`TrainConfig`."""
    p = argparse.ArgumentParser(description="Train CLUE on UTKFace age regression")
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument(
        "--packed-data",
        type=str,
        default=TrainConfig.packed_data,
        help="Optional SQLite dataset created by pack_utkface.py. Splits still use UTKFace filenames.",
    )
    p.add_argument(
        "--variant",
        type=str,
        default=TrainConfig.variant,
        choices=["fixed_noise", "variable_noise"],
        help="fixed_noise = CLUE (homoscedastic noise); variable_noise = CLUE-H (heteroscedastic noise).",
    )
    p.add_argument(
        "--architecture",
        type=normalize_architecture,
        default=TrainConfig.architecture,
        choices=AVAILABLE_ARCHITECTURES,
        help="Backbone to use: resnet18, cnn3, cnn4, vgg11, vgg13, or vgg16.",
    )
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--split-seed", type=int, default=TrainConfig.split_seed)
    p.add_argument("--img-size", type=int, default=TrainConfig.img_size)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs, help="Number of CLUE training epochs.")
    p.add_argument(
        "--pretrain-epochs",
        type=int,
        default=TrainConfig.pretrain_epochs,
        help="Optional supervised full-model warmup before CLUE.",
    )
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument(
        "--pretrain-lr",
        type=float,
        default=TrainConfig.pretrain_lr,
        help="Optional learning rate for the supervised pretraining stage. Defaults to --lr.",
    )
    p.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    p.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    p.add_argument("--val-ratio", type=float, default=TrainConfig.val_ratio)
    p.add_argument(
        "--split-manifest",
        type=str,
        default=TrainConfig.split_manifest,
        help="JSON split file (e.g. splits/utkface_seed0.json). If omitted, a train/val split is generated.",
    )
    p.add_argument(
        "--selection-metric", type=str, default=TrainConfig.selection_metric, choices=VALID_SELECTION_METRICS
    )
    p.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=TrainConfig.pretrained,
        help="Initialise the backbone with ImageNet weights.",
    )
    p.add_argument("--hidden-dim", type=int, default=TrainConfig.hidden_dim)
    p.add_argument("--proj-dim", type=int, default=TrainConfig.proj_dim)
    p.add_argument("--dropout", type=float, default=TrainConfig.dropout)
    p.add_argument(
        "--n-anchors", type=int, default=TrainConfig.n_anchors, help="Query images per step (at most the batch size)."
    )
    p.add_argument("--ell", type=float, default=TrainConfig.ell, help="RBF kernel lengthscale (CLUE).")
    p.add_argument(
        "--ell-mu", type=float, default=TrainConfig.ell_mu, help="Lengthscale of the mean kernel (CLUE-H)."
    )
    p.add_argument(
        "--ell-sigma", type=float, default=TrainConfig.ell_sigma, help="Lengthscale of the log-noise kernel (CLUE-H)."
    )
    p.add_argument(
        "--sigma-obs",
        type=float,
        default=TrainConfig.sigma_obs,
        help="Observation noise std on the standardised scale (CLUE).",
    )
    p.add_argument(
        "--sigma-f2", type=float, default=TrainConfig.sigma_f2, help="Kernel amplitude k_f(x, x) (CLUE)."
    )
    p.add_argument("--prior-mean", type=float, default=TrainConfig.prior_mean)
    p.add_argument("--prior-var", type=float, default=TrainConfig.prior_var)
    p.add_argument("--logsigma-prior-mean", type=float, default=TrainConfig.logsigma_prior_mean)
    p.add_argument("--logsigma-prior-var", type=float, default=TrainConfig.logsigma_prior_var)
    p.add_argument(
        "--anchor-severity",
        type=float,
        default=TrainConfig.anchor_severity,
        help="Pixel-noise std used to draw query images from the batch.",
    )
    p.add_argument(
        "--mc-samples", type=int, default=TrainConfig.mc_samples, help="Monte Carlo samples per query (CLUE-H)."
    )
    p.add_argument("--kl-sigma-weight", type=float, default=TrainConfig.kl_sigma_weight)
    p.add_argument("--device", type=str, default=TrainConfig.device)
    args = p.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
