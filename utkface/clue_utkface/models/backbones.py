"""Image encoders shared by all methods, and in-model ImageNet normalisation.

The paper uses an ImageNet-pretrained ResNet-18 (``resnet18``) for every method
(Appendix E.5.1). The small CNNs and VGG encoders are optional alternatives.
"""

from __future__ import annotations

import warnings
from typing import Tuple

import torch
from torch import nn
from torchvision.models import (
    ResNet18_Weights,
    VGG11_Weights,
    VGG13_Weights,
    VGG16_Weights,
    resnet18,
    vgg11,
    vgg13,
    vgg16,
)

AVAILABLE_ARCHITECTURES = (
    "resnet18",
    "cnn3",
    "cnn4",
    "vgg11",
    "vgg13",
    "vgg16",
)

_ARCHITECTURE_ALIASES = {
    "res18": "resnet18",
    "resnet": "resnet18",
    "simple_cnn3": "cnn3",
    "simple_cnn4": "cnn4",
    "small_cnn3": "cnn3",
    "small_cnn4": "cnn4",
    "vgg": "vgg11",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageNetInputNormalization:
    """Mixin for models that receive images in [0, 1] and normalise them internally.

    Keeping the normalisation inside the model lets callers (including the
    CLUE query sampler) work with unnormalised images. The statistics are
    registered as non-persistent buffers, so they are not stored in checkpoints.
    """

    def _register_imagenet_normalization(self) -> None:
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("pixel_mean", mean, persistent=False)
        self.register_buffer("pixel_std", std, persistent=False)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.pixel_mean) / self.pixel_std


class SmallCNNEncoder(nn.Module):
    """Conv-BN-ReLU-MaxPool blocks followed by global average pooling."""

    def __init__(self, channels: Tuple[int, ...]) -> None:
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ]
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        return self.pool(x)


def normalize_architecture(architecture: str) -> str:
    """Map an architecture alias (e.g. ``"res18"``) to its canonical name."""
    key = architecture.strip().lower()
    return _ARCHITECTURE_ALIASES.get(key, key)


def build_backbone(architecture: str = "resnet18", pretrained: bool = True):
    """Return ``(encoder, feature_dim)``.

    The encoder maps a normalised image batch to pooled features of shape
    ``[batch, feature_dim, 1, 1]`` (the classification head is removed). With
    ``pretrained=True``, torchvision ImageNet-1K weights are loaded where available.
    """
    architecture = normalize_architecture(architecture)

    if architecture == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        encoder = nn.Sequential(*list(backbone.children())[:-1])
        return encoder, backbone.fc.in_features

    if architecture == "cnn3":
        if pretrained:
            warnings.warn(
                "cnn3 does not have torchvision pretrained weights; using random initialization.",
                stacklevel=2,
            )
        return SmallCNNEncoder((64, 128, 256)), 256

    if architecture == "cnn4":
        if pretrained:
            warnings.warn(
                "cnn4 does not have torchvision pretrained weights; using random initialization.",
                stacklevel=2,
            )
        return SmallCNNEncoder((64, 128, 256, 512)), 512

    vgg_builders = {
        "vgg11": (vgg11, VGG11_Weights),
        "vgg13": (vgg13, VGG13_Weights),
        "vgg16": (vgg16, VGG16_Weights),
    }
    if architecture in vgg_builders:
        builder, weight_enum = vgg_builders[architecture]
        weights = weight_enum.IMAGENET1K_V1 if pretrained else None
        backbone = builder(weights=weights)
        encoder = nn.Sequential(backbone.features, backbone.avgpool)
        return encoder, backbone.classifier[0].in_features

    raise ValueError(
        f"Unsupported architecture: {architecture}. "
        f"Available options: {', '.join(AVAILABLE_ARCHITECTURES)}"
    )


__all__ = [
    "AVAILABLE_ARCHITECTURES",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImageNetInputNormalization",
    "build_backbone",
    "normalize_architecture",
]
