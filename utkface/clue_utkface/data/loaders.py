"""Split resolution and DataLoader construction for training and evaluation."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from .utkface import (
    PackedUTKFaceAgeDataset,
    StandardScaler1D,
    UTKFaceAgeDataset,
    build_split_manifest,
    load_split_manifest,
    make_train_val_split,
    make_utkface_transforms,
)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def resolve_train_val_split(cfg, source: str) -> Tuple[List[str], List[str], Dict[str, object]]:
    """Return the training and validation filenames and the split manifest.

    If ``cfg.split_manifest`` is set, the split is read from it (validated
    against ``cfg.data_root``). Otherwise a train/validation split is generated
    from ``cfg.split_seed`` and ``cfg.val_ratio``, and ``source`` is recorded in
    the generated manifest.
    """
    if cfg.split_manifest:
        split_manifest = load_split_manifest(cfg.split_manifest, root=cfg.data_root)
        train_files = list(split_manifest["train_files"])
        val_files = list(split_manifest["val_files"])
    else:
        train_files, val_files = make_train_val_split(
            cfg.data_root,
            val_ratio=cfg.val_ratio,
            seed=cfg.split_seed,
        )
        split_manifest = build_split_manifest(
            cfg.data_root,
            train_files,
            val_files,
            [],
            split_seed=cfg.split_seed,
            val_ratio=cfg.val_ratio,
            test_ratio=0.0,
            source=source,
        )

    if not train_files or not val_files:
        raise ValueError("Training requires non-empty train and validation splits.")

    return train_files, val_files, split_manifest


def build_train_val_loaders(cfg, source: str):
    """Build training/validation datasets and loaders with a target scaler fit on the training split.

    Images are read from ``cfg.packed_data`` (SQLite cache) when given, otherwise
    from ``cfg.data_root``. Returns
    ``(train_ds, val_ds, train_loader, val_loader, scaler, split_manifest)``.
    """
    train_files, val_files, split_manifest = resolve_train_val_split(cfg, source=source)
    train_tf, eval_tf = make_utkface_transforms(img_size=cfg.img_size)
    dataset_cls = PackedUTKFaceAgeDataset if cfg.packed_data else UTKFaceAgeDataset
    dataset_source = cfg.packed_data if cfg.packed_data else cfg.data_root

    # Fit the age standardiser on the raw training targets only.
    raw_train_ds = dataset_cls(dataset_source, transform=train_tf, file_list=train_files, target_scaler=None)
    scaler = StandardScaler1D()
    scaler.fit(raw_train_ds.get_raw_targets())

    train_ds = dataset_cls(dataset_source, transform=train_tf, file_list=train_files, target_scaler=scaler)
    val_ds = dataset_cls(dataset_source, transform=eval_tf, file_list=val_files, target_scaler=scaler)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_ds, val_ds, train_loader, val_loader, scaler, split_manifest


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
class DeterministicGaussianNoiseDataset(Dataset):
    """Wrap a dataset and add reproducible Gaussian noise to each image.

    The noise for item ``idx`` is drawn from a generator seeded with
    ``seed + idx``, and the noisy image is clipped to [0, 1].
    """

    def __init__(self, base_dataset: Dataset, std: float, seed: int) -> None:
        self.base_dataset = base_dataset
        self.std = float(std)
        self.seed = int(seed)
        if self.std < 0.0:
            raise ValueError("input noise std must be non-negative.")

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, target = self.base_dataset[idx]
        if self.std <= 0.0:
            return image, target

        generator = torch.Generator()
        generator.manual_seed(self.seed + int(idx))
        noise = torch.randn(image.shape, generator=generator, dtype=image.dtype)
        image = torch.clamp(image + self.std * noise, 0.0, 1.0)
        return image, target


def find_default_split_manifest(checkpoint_path: str) -> str | None:
    """Return the ``split_manifest.json`` saved next to a checkpoint, if any."""
    candidate = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "split_manifest.json")
    return candidate if os.path.exists(candidate) else None


def resolve_eval_split(
    data_root: str,
    config: Dict[str, object],
    split_name: str,
    split_manifest_path: str | None,
) -> Tuple[List[str], Dict[str, object]]:
    """Return the filenames of ``split_name`` ("train", "val" or "test") and the manifest.

    The held-out test split requires a manifest. Without one, the training-time
    train/validation split is regenerated from the checkpoint config.
    """
    if split_manifest_path:
        manifest = load_split_manifest(split_manifest_path, root=data_root)
        split_key = f"{split_name}_files"
        files = list(manifest.get(split_key, []))
        if not files:
            raise ValueError(f"Split '{split_name}' is empty in manifest: {split_manifest_path}")
        return files, manifest

    if split_name == "test":
        raise ValueError("A split manifest is required to evaluate the held-out test split.")

    split_seed = int(config.get("split_seed", config.get("seed", 0)))
    val_ratio = float(config.get("val_ratio", 0.1))
    train_files, val_files = make_train_val_split(
        data_root,
        val_ratio=val_ratio,
        seed=split_seed,
    )
    manifest = build_split_manifest(
        data_root,
        train_files,
        val_files,
        [],
        split_seed=split_seed,
        val_ratio=val_ratio,
        test_ratio=0.0,
        source="reconstructed_for_eval",
    )
    files = train_files if split_name == "train" else val_files
    return files, manifest


def build_eval_loader(
    data_root: str,
    packed_data: str | None,
    files: List[str],
    scaler: StandardScaler1D,
    img_size: int,
    batch_size: int,
    num_workers: int,
    input_noise_std: float = 0.0,
    input_noise_seed: int = 0,
) -> Tuple[Dataset, DataLoader]:
    """Build an evaluation dataset and loader (no augmentation, fixed order).

    A positive ``input_noise_std`` adds reproducible Gaussian input noise
    (``DeterministicGaussianNoiseDataset``).
    """
    _, eval_tf = make_utkface_transforms(img_size=img_size)
    dataset_cls = PackedUTKFaceAgeDataset if packed_data else UTKFaceAgeDataset
    dataset_source = packed_data if packed_data else data_root
    dataset = dataset_cls(dataset_source, transform=eval_tf, file_list=files, target_scaler=scaler)
    if input_noise_std > 0.0:
        dataset = DeterministicGaussianNoiseDataset(
            dataset,
            std=input_noise_std,
            seed=input_noise_seed,
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return dataset, loader


__all__ = [
    "DeterministicGaussianNoiseDataset",
    "build_eval_loader",
    "build_train_val_loaders",
    "find_default_split_manifest",
    "resolve_eval_split",
    "resolve_train_val_split",
]
