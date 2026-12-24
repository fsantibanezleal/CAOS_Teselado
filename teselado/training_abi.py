"""The training fingerprint: the identifier of what ``fit`` trains and how a checkpoint loads.

``TRAINING_ABI`` changes only when a release changes the training itself (the networks, the losses, the sampling, the
optimizer schedule, or the layout a checkpoint is written and read in), so that a model trained before it no longer
equals one trained after it. Models trained by any release from ``TRAINING_ABI_SINCE`` on, while ``TRAINING_ABI`` is
unchanged, are the same models: a consumer compares this number, not the release number, to decide whether a trained
checkpoint is stale. Core module: it imports no torch.

A change that concerns one codec is stated for that codec alone: :func:`of` gives the pair (number, release since) of a
codec, which is its own entry when the codec has one and (``TRAINING_ABI``, ``TRAINING_ABI_SINCE``) otherwise. Add or
bump the entry of a codec when only its training changes; bump ``TRAINING_ABI`` when every learned codec's does.
"""
from __future__ import annotations

TRAINING_ABI = 1
TRAINING_ABI_SINCE = "0.1.1"  # the release that set TRAINING_ABI to its current value (the PyPI version)

# codecs whose training changed on its own: codec id to (number, release since)
_PER_CODEC: dict[str, tuple[int, str]] = {
    "set-field": (2, "0.1.3"),  # deviations scaled by their RMS over the training fields, no longer by the value range
}


def of(codec_id: str) -> tuple[int, str]:
    """The training fingerprint (number, release since) of the codec ``codec_id``; an unknown id gives the default."""
    return _PER_CODEC.get(codec_id, (TRAINING_ABI, TRAINING_ABI_SINCE))


__all__ = ["TRAINING_ABI", "TRAINING_ABI_SINCE", "of"]
