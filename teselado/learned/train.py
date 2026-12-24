"""Training of the learned codecs: AdamW with linear warm-up and cosine decay, gradient clipping, the best state of the
validation relative L2 kept, and the record the checkpoint manifest needs."""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from teselado.domain import Domain
from teselado.learned.base import LearnedCodec, distinct_domains

PRECISIONS = ("fp32", "bf16")


def _lr_factor(step: int, steps: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def _want(domain: Domain) -> tuple[int, ...]:
    return tuple(domain.shape) if domain.shape is not None else (domain.n_values,)


def _collect(samples, domain: Domain | list[Domain], what: str) -> list[np.ndarray]:
    """The fields as arrays (memory maps stay maps), each checked against its own domain's shape (``domain`` is one
    Domain or one per field)."""
    arrays = [np.asarray(s) for s in samples]
    if not isinstance(domain, Domain) and len(domain) != len(arrays):
        raise ValueError(f"{what}: {len(domain)} domains for {len(arrays)} fields")
    for i, a in enumerate(arrays):
        want = _want(domain if isinstance(domain, Domain) else domain[i])
        if a.shape != want:
            raise ValueError(f"{what} field {i} has shape {a.shape}, its domain has {want}")
    return arrays


def _domains(domain, n: int, what: str) -> Domain | list[Domain]:
    """One Domain stays; a sequence becomes a list of ``n`` Domains, or its first Domain when all are identical."""
    if isinstance(domain, Domain):
        return domain
    doms = list(domain)
    if len(doms) != n:
        raise ValueError(f"{what}: {len(doms)} domains for {n} fields")
    if doms and len({d.sha256() for d in doms}) == 1:
        return doms[0]
    return doms


def _members(*domains) -> list[Domain]:
    out: list[Domain] = []
    for d in domains:
        out.extend([d] if isinstance(d, Domain) else d)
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
    domain: Domain | Sequence[Domain],
    *,
    steps: int,
    batch: int | None = None,
    lr: float = 2e-4,
    warmup: int = 500,
    seed: int = 0,
    device: str = "cpu",
    val_samples=None,
    val_domains: Domain | Sequence[Domain] | None = None,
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
    kept as ``codec.training_record``: besides the settings it holds ``curve`` (``[step, relative L2]`` at every
    evaluation), ``train_seconds`` (the training steps) and ``eval_seconds`` (the evaluations), and, for codecs that
    predict patch means, ``val_rel_l2_mean`` (the relative L2 of the patch means alone, the reference the network must
    beat).

    ``domain`` is one Domain or a sequence with one Domain per training field (``val_domains`` likewise for
    ``val_samples``): codecs with ``multi_domain`` (``set-field``, ``tessellation``) train on fields with each their own
    mesh; a codec that trains on one grid raises ValueError unless all the domains are identical.
    """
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

    raw = list(samples)
    if not raw:
        raise ValueError("fit needs at least one training field")
    domain = _domains(domain, len(raw), "training")
    if val_samples is not None:
        val_raw = list(val_samples)
        if not val_raw:
            raise ValueError("val_samples is empty")
        if val_domains is not None:
            vdom = _domains(val_domains, len(val_raw), "validation")
        elif isinstance(domain, Domain):
            vdom = domain
        else:
            raise ValueError("val_samples with a sequence of domains needs val_domains, one per validation field")
    elif val_domains is not None:
        raise ValueError("val_domains was given without val_samples")
    members = _members(domain, *([vdom] if val_samples is not None else []))
    if len({d.sha256() for d in members}) > 1 and not codec.multi_domain:
        raise ValueError(
            f"{codec.id} trains on one grid: the fields have {len({d.sha256() for d in members})} distinct "
            "domains, use set-field or tessellation for fields with their own mesh"
        )
    for d in {d.sha256(): d for d in members}.values():
        codec._check_domain(d)
    fields = _collect(raw, domain, "training")
    if val_samples is not None:
        val, val_source = _collect(val_raw, vdom, "validation"), "given"
    elif len(fields) >= 5:
        k = max(1, len(fields) // 10)
        fields, val, val_source = fields[:-k], fields[-k:], "holdout"
        if isinstance(domain, Domain):
            vdom = domain
        else:
            domain, vdom = domain[:-k], domain[-k:]
    else:
        val, val_source, vdom = fields, "train", domain
    lo, hi = _range(fields)

    # every distinct training and validation domain keeps its structures for the whole run: a batch draws over all the
    # fields, and a cache smaller than their number would rebuild what it evicted at almost every step
    held = distinct_domains(domain, vdom)
    caches = codec._caches()
    for c in caches:
        c.reserve(len(held))
    try:
        lo, hi = codec._scale_range(fields, domain, lo, hi)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        module = codec._build_module()
        ctx = codec._prepare(fields, domain, lo, hi, val_domains=vdom)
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
        curve: list[list] = []
        clock = {"train": 0.0, "eval": 0.0}
        mean_ref: list[float] = []  # the patch-mean reference does not depend on the network: the first value stands

        def evaluate(step: int) -> None:
            t0 = time.perf_counter()
            module.eval()
            m = codec._validate(module, ctx, val, vdom, lo, hi, device)
            module.train()
            curve.append([int(step), float(m["rel_l2"])])
            if "rel_l2_mean" in m and not mean_ref:
                mean_ref.append(float(m["rel_l2_mean"]))
            clock["eval"] += time.perf_counter() - t0
            if m["rel_l2"] < best["rel_l2"] or best["state"] is None:
                best.update(rel_l2=m["rel_l2"], step=step, metrics=m,
                            state={k: v.detach().cpu().clone() for k, v in module.state_dict().items()})

        last_loss = math.nan
        for step in range(steps):
            t0 = time.perf_counter()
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
            clock["train"] += time.perf_counter() - t0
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
            "curve": curve,
            "train_seconds": float(clock["train"]),
            "eval_seconds": float(clock["eval"]),
        }
        if mean_ref:
            record["val_rel_l2_mean"] = mean_ref[0]
        for k in ("codebook_usage", "perplexity"):
            if k in best["metrics"]:
                record[k] = float(best["metrics"][k])
        codec.training_record = record
        return record
    finally:
        for c in caches:
            c.restore()
