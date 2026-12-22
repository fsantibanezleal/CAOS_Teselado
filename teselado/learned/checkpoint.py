"""Checkpoints for the product's train stage: a ``torch.save`` file of the weights and what the manifest needs.

``save_checkpoint`` writes the file and returns its size, its SHA-256, the ``architecture`` object (name, params,
n_parameters) and the ``training`` and ``metrics`` objects of contract checkpoint-manifest 1.0.0 (the product adds
``split_sha256``). ``load_checkpoint`` refuses a size or hash that differs from the manifest before it unpickles
anything, naming both values, and returns a codec of the registered class with the state loaded.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, NamedTuple

import torch

from teselado.codecs import base as _registry
from teselado.learned.base import LearnedCodec

SCHEMA = "teselado.learned-checkpoint/v1"
TRAINING_KEYS = ("epochs", "steps", "batch", "lr", "seed", "device", "precision")
_STATS = ("cluster_size", "embed_avg")  # EMA statistics of the VQ codebook: state, not parameters


class Checkpoint(NamedTuple):
    """What the manifest records: ``bytes`` and ``sha256`` of the weights file, then the objects of its sections."""

    bytes: int
    sha256: str
    architecture: dict[str, Any]
    training: dict[str, Any]
    metrics: dict[str, float]


def n_parameters(module: torch.nn.Module) -> int:
    """Learnable parameters plus the codebook (every floating tensor of the state except the EMA statistics)."""
    return sum(
        int(v.numel()) for k, v in module.state_dict().items()
        if v.is_floating_point() and not k.endswith(_STATS)
    )


def save_checkpoint(codec: LearnedCodec, path, training: dict[str, Any] | None = None) -> Checkpoint:
    """Write the weights of a codec with a state; ``training`` defaults to the record of its last ``fit``."""
    if codec._module is None:
        raise RuntimeError(f"{codec.id} has no state to save: call fit(...) or load_state(path) first")
    rec = training if training is not None else codec.training_record
    if rec is None:
        raise ValueError(f"{codec.id} has no training record (it was not fitted here): pass training={{...}}")
    missing = [k for k in TRAINING_KEYS if k not in rec]
    if missing:
        raise ValueError(f"the training record lacks {missing}")
    train = {k: rec[k] for k in TRAINING_KEYS}
    metrics = {k: float(rec[k]) for k in ("val_rel_l2", "codebook_usage", "perplexity") if k in rec}
    arch = {"name": codec.id, "params": codec.arch_params(), "n_parameters": n_parameters(codec._module)}
    lo, hi = codec.lo_hi
    payload = {
        "schema": SCHEMA,
        "architecture": json.dumps(arch, sort_keys=True),
        "training": json.dumps(train, sort_keys=True),
        "metrics": json.dumps(metrics, sort_keys=True),
        "scale": [lo, hi],
        "state_sha256": codec.state_sha256,
        "weights": {k: v.detach().cpu().contiguous() for k, v in codec._module.state_dict().items()},
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    data = buf.getvalue()
    Path(path).write_bytes(data)
    return Checkpoint(len(data), hashlib.sha256(data).hexdigest(), arch, train, metrics)


def load_checkpoint(path, sha256: str, nbytes: int | None = None) -> LearnedCodec:
    """Load a checkpoint written by :func:`save_checkpoint` into a new codec; ValueError on a size or hash mismatch."""
    data = Path(path).read_bytes()
    if nbytes is not None and len(data) != int(nbytes):
        raise ValueError(f"checkpoint {Path(path).name} has {len(data)} bytes but the manifest says {int(nbytes)}")
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ValueError(f"checkpoint {Path(path).name} has sha256 {got} but the manifest says {sha256}")
    try:
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if payload["schema"] != SCHEMA:
            raise ValueError(f"unknown checkpoint schema {payload['schema']!r}")
        arch = json.loads(payload["architecture"])
        lo, hi = payload["scale"]
        weights = payload["weights"]
    except (KeyError, TypeError, ValueError, RuntimeError, EOFError) as exc:
        raise ValueError(f"cannot read checkpoint {Path(path).name}: {exc}") from exc
    codec = _registry.get(arch["name"], **arch["params"])
    if not isinstance(codec, LearnedCodec):
        raise ValueError(f"checkpoint names codec {arch['name']!r}, which is not a learned codec")
    module = codec._build_module()
    try:
        module.load_state_dict(weights)
    except RuntimeError as exc:
        raise ValueError(f"the weights do not fit the {arch['name']} architecture: {exc}") from exc
    codec._install(module, float(lo), float(hi))
    if codec.state_sha256 != payload["state_sha256"]:
        raise ValueError(
            f"the loaded state hashes to {codec.state_sha256} but the checkpoint recorded {payload['state_sha256']}"
        )
    codec.training_record = {**json.loads(payload["training"]), **json.loads(payload["metrics"])}
    return codec
