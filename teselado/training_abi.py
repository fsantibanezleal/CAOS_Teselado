"""The training fingerprint: the identifier of what ``fit`` trains and how a checkpoint loads.

``TRAINING_ABI`` changes only when a release changes the training itself (the networks, the losses, the sampling, the
optimizer schedule, or the layout a checkpoint is written and read in), so that a model trained before it no longer
equals one trained after it. Models trained by any release from ``TRAINING_ABI_SINCE`` on, while ``TRAINING_ABI`` is
unchanged, are the same models: a consumer compares this number, not the release number, to decide whether a trained
checkpoint is stale. Core module: it imports no torch.
"""
from __future__ import annotations

TRAINING_ABI = 1
TRAINING_ABI_SINCE = "0.1.1"  # the release that set TRAINING_ABI to its current value (the PyPI version)

__all__ = ["TRAINING_ABI", "TRAINING_ABI_SINCE"]
