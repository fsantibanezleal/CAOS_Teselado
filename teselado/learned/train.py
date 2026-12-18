"""Training of the learned codecs: AdamW with linear warm-up and cosine decay, gradient clipping, the best state of the
validation relative L2 kept, and the record the checkpoint manifest needs."""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch

from teselado.domain import Domain
from teselado.learned.base import LearnedCodec

PRECISIONS = ("fp32", "bf16")


def _lr_factor(step: int, steps: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def _collect(samples, domain: Domain, what: str) -> list[np.ndarray]:
    """The fields as arrays (memory maps stay maps), each checked against the domain's shape."""
    want = tuple(domain.shape) if domain.shape is not None else (domain.n_values,)
    out = []
    for i, s in enumerate(samples):
        a = np.asarray(s)
        if a.shape != want:
            raise ValueError(f"{what} field {i} has shape {a.shape}, the domain has {want}")
        out.append(a)
    return out


def _range(fields: list[np.ndarray]) -> tuple[float, float]:
    lo, hi = math.inf, -math.inf
    for i, a in enumerate(fields):
        mn, mx = float(np.min(a)), float(np.max(a))
        if not (math.isfinite(mn) and math.isfinite(mx)):
            raise ValueError(f"training field {i} has non-finite values")
        lo, hi = min(lo, mn), max(hi, mx)
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def fit(
    codec: LearnedCodec,
    samples,
    domain: Domain,
    *,
    steps: int,
    batch: int | None = None,
    lr: float = 2e-4,
    warmup: int = 500,
    seed: int = 0,
    device: str = "cpu",
    val_samples=None,
    eval_every: int = 500,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Train ``codec`` on fields of ``domain`` and install the state of the best validation relative L2.

    ``samples`` is any iterable of arrays in the domain's shape (memory-mapped records are fine); grids are cropped at
    random (64 x 64, or the whole field when smaller), ``set-field`` draws random patches of its tessellation, both
    deterministic for ``seed``. Loss: mean squared error in the scaled units plus the quantizer's own terms (the
    commitment loss of the VQ-VAE). AdamW (weight decay 1e-4), warm-up (clamped to half the steps) then cosine decay
    to zero, gradient norm clipped at 1. Without ``val_samples`` the last tenth of the fields (at least one) is held
    out when there are five or more, otherwise validation reuses the training fields (``val_source`` says which).
    ``bf16`` autocasts on CUDA only. An epoch is ``len(train fields)`` drawn crops. Returns the training record, also
    kept as ``codec.training_record``.
    """
    codec._check_domain(domain)
    if isinstance(steps, bool) or int(steps) < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    steps = int(steps)
    batch = int(codec.default_batch if batch is None else batch)
    if batch < 1:
        raise ValueError(f"batch must be a positive integer, got {batch}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was asked but CUDA is not available in this torch build")
    if precision == "bf16" and device != "cuda":
        raise ValueError("precision='bf16' autocasts on CUDA only: pass device='cuda' or precision='fp32'")
    if not float(lr) > 0:
        raise ValueError(f"lr must be positive, got {lr}")

    fields = _collect(samples, domain, "training")
    if not fields:
        raise ValueError("fit needs at least one training field")
    if val_samples is not None:
        val, val_source = _collect(val_samples, domain, "validation"), "given"
        if not val:
            raise ValueError("val_samples is empty")
    elif len(fields) >= 5:
        k = max(1, len(fields) // 10)
        fields, val, val_source = fields[:-k], fields[-k:], "holdout"
    else:
        val, val_source = fields, "train"
    lo, hi = _range(fields)

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    module = codec._build_module()
    ctx = codec._prepare(fields, domain, lo, hi)
    if codec.id == "vqvae":
        need = codec._params["codebook_size"]
        per_crop = math.prod(n // codec._params["downsample"] for n in ctx["padded"])
        if batch * per_crop < need:
            raise ValueError(
                f"a batch of {batch} gives {batch * per_crop} latent vectors but the k-means initialisation of the "
                f"codebook needs at least codebook_size={need}: raise batch or lower codebook_size"
            )
    module.to(device).train()
    opt = torch.optim.AdamW(module.parameters(), lr=float(lr), weight_decay=1e-4)
    warm = min(int(warmup), steps // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, steps, warm))
    use_amp = precision == "bf16"

    def to_device(b):
        return tuple(t.to(device) for t in b) if isinstance(b, tuple) else b.to(device)

    best: dict[str, Any] = {"rel_l2": math.inf, "state": None, "step": 0, "metrics": {}}

    def evaluate(step: int) -> None:
        module.eval()
        m = codec._validate(module, ctx, val, domain, lo, hi, device)
        module.train()
        if m["rel_l2"] < best["rel_l2"] or best["state"] is None:
            best.update(rel_l2=m["rel_l2"], step=step, metrics=m,
                        state={k: v.detach().cpu().clone() for k, v in module.state_dict().items()})

    last_loss = math.nan
    for step in range(steps):
        b = to_device(codec._train_batch(ctx, fields, domain, rng, batch, lo, hi))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = codec._train_loss(module, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.detach())
        if not math.isfinite(last_loss):
            raise RuntimeError(f"the training loss became {last_loss} at step {step}: lower lr")
        if (step + 1) % int(eval_every) == 0 or step + 1 == steps:
            evaluate(step + 1)

    module.load_state_dict(best["state"])
    codec._install(copy.deepcopy(module).cpu(), lo, hi)
    record: dict[str, Any] = {
        "steps": steps,
        "epochs": max(1, math.ceil(steps * batch / len(fields))),
        "batch": batch,
        "lr": float(lr),
        "seed": int(seed),
        "device": device,
        "precision": precision,
        "val_rel_l2": float(best["rel_l2"]),
        "selected_step": int(best["step"]),
        "final_train_loss": last_loss,
        "n_train": len(fields),
        "n_val": len(val),
        "val_source": val_source,
        "lo": lo,
        "hi": hi,
    }
    for k in ("codebook_usage", "perplexity"):
        if k in best["metrics"]:
            record[k] = float(best["metrics"][k])
    codec.training_record = record
    return record
