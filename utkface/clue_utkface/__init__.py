"""CLUE on UTKFace age regression: library code shared by the training and evaluation scripts.

Subpackages and modules:

* :mod:`.data`: UTKFace parsing, splits, SQLite packing and data loaders.
* :mod:`.models`: image backbones, the CLUE regressor and the baseline models.
* :mod:`.objectives`: the CLUE (``fixed_noise``) and CLUE-H (``variable_noise``) training objectives.
* :mod:`.prediction`: predictive distributions for every method.
* :mod:`.metrics`: accuracy, NLL, CRPS, calibration and interval metrics.
* :mod:`.checkpoints`: rebuilding a model and its target scaler from a checkpoint.
* :mod:`.utils`: seeding, method names, JSON output and model-selection metrics.
"""

__all__ = ["checkpoints", "data", "metrics", "models", "objectives", "prediction", "utils"]
