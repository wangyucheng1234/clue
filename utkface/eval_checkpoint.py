#!/usr/bin/env python3
"""Evaluate a trained UTKFace checkpoint (any method) on a held-out split.

The method is read from the checkpoint configuration. The evaluator rebuilds
the network and the training-split target scaler, and reads the same split
manifest as training: by default the ``split_manifest.json`` next to the
checkpoint. It reports, in years:

* accuracy: RMSE and MAE of the predictive mean;
* probabilistic metrics: NLL of the method's own predictive distribution
  (Gaussian for CLUE / CLUE-H, Student-t for EDR / EDR-ELBO, and a Gaussian
  mixture over stochastic passes for MC Dropout / MFVI-BNN), CRPS, ECE, and
  empirical coverage and width of central intervals at 50/80/90/95%;
* uncertainty summaries: mean epistemic / aleatoric / predictive variance;
* timing: training time from ``history.json`` and evaluation wall-clock times.

With ``--input-noise-std-grid``, the split is evaluated once per level of
deterministic Gaussian pixel noise, and deltas to the noise-free row are added.

Metric definitions are in :mod:`clue_utkface.metrics`; predictive distributions
are in :mod:`clue_utkface.prediction`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from clue_utkface.checkpoints import build_scaler, default_device, load_model
from clue_utkface.data import (
    StandardScaler1D,
    build_eval_loader,
    find_default_split_manifest,
    resolve_eval_split,
)
from clue_utkface.metrics import gaussian_nll, regression_metrics, uncertainty_metrics
from clue_utkface.prediction import (
    predict_der,
    predict_fixed_noise,
    predict_sampled_gaussian,
    predict_variable_noise,
)
from clue_utkface.utils import normalize_baseline_method, save_json


def parse_args() -> argparse.Namespace:
    """Command-line options; unset data and loader options fall back to the checkpoint config."""
    parser = argparse.ArgumentParser(description="Evaluate a saved UTKFace checkpoint on a held-out split")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--split-manifest", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--packed-data", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=default_device())
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--predictions-csv", type=str, default=None)
    parser.add_argument("--noise-summary-csv", type=str, default=None)
    parser.add_argument("--predictive-samples", type=int, default=None)
    parser.add_argument("--mc-metrics-samples", type=int, default=256)
    parser.add_argument("--input-noise-std", type=float, default=0.0)
    parser.add_argument("--input-noise-std-grid", type=float, nargs="+", default=None)
    parser.add_argument("--input-noise-seed", type=int, default=0)
    return parser.parse_args()


def resolve_input_noise_stds(args: argparse.Namespace) -> List[float]:
    """Input-noise standard deviations to evaluate: ``--input-noise-std-grid`` or the single ``--input-noise-std``."""
    noise_stds = list(args.input_noise_std_grid) if args.input_noise_std_grid else [float(args.input_noise_std)]
    if not noise_stds:
        return [0.0]
    for value in noise_stds:
        if value < 0.0:
            raise ValueError("Input noise std values must be non-negative.")
    return [float(value) for value in noise_stds]


def evaluate_predictions(
    model: nn.Module,
    config: Dict[str, object],
    loader: DataLoader,
    scaler: StandardScaler1D,
    device: str,
    predictive_samples: int | None,
) -> Tuple[Dict[str, object], float, str]:
    """Run the method-specific predictor; return ``(pred, nll, run_type)``.

    CLUE and CLUE-H are scored with a Gaussian NLL; EDR / EDR-ELBO use the
    Student-t predictive and MC Dropout / MFVI-BNN the Gaussian mixture over
    ``predictive_samples`` stochastic passes (default: the training ``eval_samples``).
    """
    if "variant" in config:
        if config["variant"] == "fixed_noise":
            pred = predict_fixed_noise(
                model,
                loader,
                scaler,
                sigma_obs=float(config.get("sigma_obs", 0.15)),
                device=device,
            )
        else:
            pred = predict_variable_noise(model, loader, scaler, device)
        nll = gaussian_nll(pred["y_true"], pred["y_pred"], pred["predictive_var"])
        return pred, nll, f"clue_{config['variant']}"

    method = normalize_baseline_method(str(config["method"]))
    if method in {"der", "der_elbo"}:
        pred = predict_der(model, loader, scaler, device)
    else:
        num_samples = int(predictive_samples or config.get("eval_samples", 30))
        pred = predict_sampled_gaussian(
            model=model,
            loader=loader,
            scaler=scaler,
            device=device,
            num_samples=num_samples,
            use_mc_dropout=method == "mc_dropout",
        )
    return pred, float(pred["nll"]), method


def save_predictions_csv(path: str, pred: Dict[str, object]) -> None:
    """Write per-image predictions (years; variances in years^2) to a CSV file."""
    rows = len(pred["y_true"])
    fieldnames = [
        "y_true",
        "y_pred",
        "epistemic_var",
        "aleatoric_var",
        "predictive_var",
    ]
    if "mu_logsigma" in pred:
        fieldnames.extend(["mu_logsigma", "var_logsigma"])
    if "student_df" in pred:
        fieldnames.extend(["student_df", "student_scale"])

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(rows):
            row = {
                "y_true": float(pred["y_true"][idx, 0]),
                "y_pred": float(pred["y_pred"][idx, 0]),
                "epistemic_var": float(pred["epistemic_var"][idx, 0]),
                "aleatoric_var": float(pred["aleatoric_var"][idx, 0]),
                "predictive_var": float(pred["predictive_var"][idx, 0]),
            }
            if "mu_logsigma" in pred:
                row["mu_logsigma"] = float(pred["mu_logsigma"][idx, 0])
                row["var_logsigma"] = float(pred["var_logsigma"][idx, 0])
            if "student_df" in pred:
                row["student_df"] = float(pred["student_df"][idx, 0])
                row["student_scale"] = float(pred["student_scale"][idx, 0])
            writer.writerow(row)


def save_results_csv(path: str, rows: List[Dict[str, object]]) -> None:
    """Write one row per input-noise setting; columns are the union of all keys, in first-seen order."""
    if not rows:
        raise ValueError("Expected at least one row to write.")

    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def finite_float(value: object) -> float | None:
    """``float(value)`` if it is a finite number, otherwise ``None``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def summarize_training_time(checkpoint_path: str, checkpoint: Dict[str, object]) -> Dict[str, object]:
    """Training-time statistics from the checkpoint and the ``history.json`` next to it."""
    summary: Dict[str, object] = {}
    metrics = checkpoint.get("metrics")
    if isinstance(metrics, dict):
        checkpoint_epoch = checkpoint.get("epoch", metrics.get("epoch"))
        if checkpoint_epoch is not None:
            summary["checkpoint_epoch"] = checkpoint_epoch
        if metrics.get("stage") is not None:
            summary["checkpoint_stage"] = metrics["stage"]
        if metrics.get("stage_epoch") is not None:
            summary["checkpoint_stage_epoch"] = metrics["stage_epoch"]
        train_time = finite_float(metrics.get("train_time_sec"))
        if train_time is not None:
            summary["checkpoint_train_time_sec"] = train_time

    history_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "history.json")
    if not os.path.exists(history_path):
        return summary

    try:
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
    except (OSError, json.JSONDecodeError):
        return summary

    if not isinstance(history, list):
        return summary

    records = [record for record in history if isinstance(record, dict)]
    train_times = [
        value
        for value in (finite_float(record.get("train_time_sec")) for record in records)
        if value is not None
    ]
    if train_times:
        summary["history_path"] = os.path.abspath(history_path)
        summary["train_epochs_recorded"] = len(train_times)
        summary["train_time_sec_total"] = float(sum(train_times))
        summary["train_time_sec_per_epoch"] = float(sum(train_times) / len(train_times))
        summary["train_time_sec_per_epoch_std"] = (
            float(np.std(train_times, ddof=1)) if len(train_times) > 1 else 0.0
        )

    checkpoint_epoch = summary.get("checkpoint_epoch")
    if checkpoint_epoch is not None and "checkpoint_train_time_sec" not in summary:
        for record in records:
            if record.get("epoch") == checkpoint_epoch:
                train_time = finite_float(record.get("train_time_sec"))
                if train_time is not None:
                    summary["checkpoint_train_time_sec"] = train_time
                break

    return summary


def add_noise_baseline_deltas(results: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Add differences (and ratios) relative to the noise-free row, or the first row if none is noise-free."""
    if not results:
        return results

    baseline = next((row for row in results if abs(float(row["input_noise_std"])) < 1e-12), results[0])
    baseline_epistemic_std_mean = float(baseline["epistemic_std_mean"])
    baseline_epistemic_var_mean = float(baseline["epistemic_var_mean"])
    baseline_rmse = float(baseline["rmse"])

    augmented: List[Dict[str, object]] = []
    for row in results:
        item = dict(row)
        item["baseline_input_noise_std"] = float(baseline["input_noise_std"])
        item["epistemic_std_mean_delta_from_baseline"] = float(item["epistemic_std_mean"]) - baseline_epistemic_std_mean
        item["epistemic_var_mean_delta_from_baseline"] = float(item["epistemic_var_mean"]) - baseline_epistemic_var_mean
        item["rmse_delta_from_baseline"] = float(item["rmse"]) - baseline_rmse
        if baseline_epistemic_std_mean > 0.0:
            item["epistemic_std_mean_ratio_to_baseline"] = float(item["epistemic_std_mean"]) / baseline_epistemic_std_mean
        else:
            item["epistemic_std_mean_ratio_to_baseline"] = None
        augmented.append(item)
    return augmented


def main() -> None:
    """Evaluate one checkpoint at each requested input-noise level and write the requested outputs."""
    args = parse_args()
    noise_stds = resolve_input_noise_stds(args)
    if len(noise_stds) > 1 and args.predictions_csv:
        raise ValueError("Predictions CSV can only be written when evaluating a single input-noise setting.")

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model, config = load_model(checkpoint, args.device)
    training_time_summary = summarize_training_time(args.checkpoint, checkpoint)

    data_root = args.data_root or config.get("data_root")
    if not data_root:
        raise ValueError("Data root must be provided via --data-root or saved in the checkpoint config.")
    packed_data = args.packed_data or config.get("packed_data")

    split_manifest_path = args.split_manifest or find_default_split_manifest(args.checkpoint) or config.get("split_manifest")
    files, manifest = resolve_eval_split(
        data_root=str(data_root),
        config=config,
        split_name=args.split,
        split_manifest_path=str(split_manifest_path) if split_manifest_path else None,
    )

    scaler = build_scaler(checkpoint["scaler_mean"], checkpoint["scaler_std"])
    batch_size = int(args.batch_size or config.get("batch_size", 64))
    num_workers = int(args.num_workers if args.num_workers is not None else config.get("num_workers", 4))
    img_size = int(config.get("img_size", 224))
    sweep_start = time.perf_counter()
    raw_results: List[Dict[str, object]] = []
    last_pred: Dict[str, object] | None = None

    for noise_std in noise_stds:
        run_start = time.perf_counter()
        dataset, loader = build_eval_loader(
            data_root=str(data_root),
            packed_data=str(packed_data) if packed_data else None,
            files=files,
            scaler=scaler,
            img_size=img_size,
            batch_size=batch_size,
            num_workers=num_workers,
            input_noise_std=noise_std,
            input_noise_seed=args.input_noise_seed,
        )
        setup_time_sec = time.perf_counter() - run_start

        eval_start = time.perf_counter()
        prediction_start = time.perf_counter()
        pred, nll, run_type = evaluate_predictions(
            model=model,
            config=config,
            loader=loader,
            scaler=scaler,
            device=args.device,
            predictive_samples=args.predictive_samples,
        )
        prediction_time_sec = time.perf_counter() - prediction_start

        metric_start = time.perf_counter()
        metrics = regression_metrics(pred["y_true"], pred["y_pred"])
        extra_metrics = uncertainty_metrics(pred, mc_metric_samples=args.mc_metrics_samples)
        metric_time_sec = time.perf_counter() - metric_start
        evaluation_time_sec = time.perf_counter() - eval_start
        end_to_end_time_sec = time.perf_counter() - run_start

        result = {
            "checkpoint": os.path.abspath(args.checkpoint),
            "data_root": os.path.abspath(str(data_root)),
            "packed_data": os.path.abspath(str(packed_data)) if packed_data else None,
            "split_manifest": os.path.abspath(str(split_manifest_path)) if split_manifest_path else None,
            "split": args.split,
            "run_type": run_type,
            "architecture": config.get("architecture"),
            "seed": config.get("seed"),
            "split_seed": manifest.get("split_seed"),
            "n_samples": len(dataset),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "nll": nll,
            "predictive_distribution": pred.get("predictive_distribution", "gaussian"),
            "predictive_samples": pred.get("predictive_samples"),
            "input_noise_type": "none" if noise_std <= 0.0 else "gaussian",
            "input_noise_std": float(noise_std),
            "input_noise_seed": int(args.input_noise_seed),
            **training_time_summary,
            "setup_time_sec": setup_time_sec,
            "prediction_time_sec": prediction_time_sec,
            "metric_time_sec": metric_time_sec,
            "evaluation_time_sec": evaluation_time_sec,
            "end_to_end_time_sec": end_to_end_time_sec,
            "prediction_samples_per_sec": float(len(dataset) / max(prediction_time_sec, 1e-8)),
            "evaluation_samples_per_sec": float(len(dataset) / max(evaluation_time_sec, 1e-8)),
            "end_to_end_samples_per_sec": float(len(dataset) / max(end_to_end_time_sec, 1e-8)),
        }
        result.update(extra_metrics)
        raw_results.append(result)
        last_pred = pred

    results = add_noise_baseline_deltas(raw_results)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        if len(results) == 1:
            save_json(args.output, results[0])
        else:
            save_json(
                args.output,
                {
                    "checkpoint": os.path.abspath(args.checkpoint),
                    "split": args.split,
                    "input_noise_seed": int(args.input_noise_seed),
                    "sweep_total_time_sec": time.perf_counter() - sweep_start,
                    "results": results,
                },
            )
    if args.noise_summary_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.noise_summary_csv)), exist_ok=True)
        save_results_csv(args.noise_summary_csv, results)
    if args.predictions_csv and last_pred is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.predictions_csv)), exist_ok=True)
        save_predictions_csv(args.predictions_csv, last_pred)

    for result in results:
        print(
            f"[{result['run_type']}] split={result['split']} noise_std={result['input_noise_std']:.4f} "
            f"n={result['n_samples']} rmse={result['rmse']:.4f} mae={result['mae']:.4f} "
            f"nll={result['nll']:.4f} epi_std_mean={result['epistemic_std_mean']:.4f} "
            f"crps={result['crps']:.4f} ece={result['ece']:.4f} "
            f"eval_time={result['evaluation_time_sec']:.2f}s"
        )
    if args.output:
        print(f"metrics written to: {args.output}")
    if args.noise_summary_csv:
        print(f"noise summary written to: {args.noise_summary_csv}")
    if args.predictions_csv:
        print(f"predictions written to: {args.predictions_csv}")



if __name__ == "__main__":
    main()
