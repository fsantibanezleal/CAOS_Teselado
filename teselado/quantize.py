"""Dual quantization with a pointwise bound (Tian et al. 2020, cuSZ, doi:10.1145/3410463.3414624), bound verification
and generalised Lloyd (LBG) vector quantization."""
from __future__ import annotations

import numpy as np

_MAX_CODE = 2.0**52


def _check_eps(eps: float) -> float:
    eps = float(eps)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    return eps


def dual_quantize(x, eps: float) -> np.ndarray:
    """Integer codes ``rint(x / (2 eps))`` in float64, as int64.

    Raises ValueError when ``max|x| / (2 eps)`` exceeds 2**52: a bound that fine is outside float64 exactness.
    """
    eps = _check_eps(eps)
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return np.zeros(a.shape, dtype=np.int64)
    scaled = a / (2.0 * eps)
    peak = float(np.max(np.abs(scaled)))
    if not peak <= _MAX_CODE:
        raise ValueError(f"max|x| / (2 eps) = {peak:.3g} exceeds 2**52: eps is too fine for float64 exactness")
    return np.rint(scaled).astype(np.int64)


def dequantize(q, eps: float) -> np.ndarray:
    """``q * (2 eps)`` in float64."""
    eps = _check_eps(eps)
    return np.asarray(q).astype(np.float64) * (2.0 * eps)


def verify_bound(x, x_hat, eps: float) -> np.ndarray:
    """Flat indices where ``|x - x_hat| > eps`` in float64 (NaN or infinite decoded values count as violations)."""
    err = np.abs(np.asarray(x, dtype=np.float64).reshape(-1) - np.asarray(x_hat, dtype=np.float64).reshape(-1))
    with np.errstate(invalid="ignore"):
        return np.flatnonzero(~(err <= float(eps))).astype(np.int64)


def _assign(v: np.ndarray, cb: np.ndarray, chunk: int = 1 << 15):
    n = v.shape[0]
    asg = np.empty(n, dtype=np.int64)
    dist = np.empty(n, dtype=np.float64)
    c2 = (cb * cb).sum(axis=1)
    for s in range(0, n, chunk):
        blk = v[s : s + chunk]
        d = (blk * blk).sum(axis=1)[:, None] - 2.0 * blk @ cb.T + c2[None, :]
        j = np.argmin(d, axis=1)
        asg[s : s + chunk] = j
        dist[s : s + chunk] = np.maximum(d[np.arange(blk.shape[0]), j], 0.0)
    return asg, dist


def _lloyd_iterations(v: np.ndarray, cb: np.ndarray, iters: int):
    k = cb.shape[0]
    asg, dist = _assign(v, cb)
    for _ in range(iters):
        counts = np.bincount(asg, minlength=k)
        new = np.empty_like(cb)
        for d in range(v.shape[1]):
            new[:, d] = np.bincount(asg, weights=v[:, d], minlength=k)
        nz = counts > 0
        new[nz] /= counts[nz, None]
        empty = np.flatnonzero(~nz)
        if empty.size:
            far = np.argsort(-dist, kind="stable")[: empty.size]
            new[empty] = v[far]
        asg2, dist2 = _assign(v, new)
        cb, asg, dist = new, asg2, dist2
    return cb, asg, dist


def lloyd(vectors, k: int, iters: int = 30, seed: int = 0):
    """Generalised Lloyd with codebook splitting (LBG).

    Starts from the mean, splits every code by a small perturbation (1e-3 times the data scale, in a direction drawn
    from ``seed``) until ``k`` codes (``k`` a power of two), with ``iters`` Lloyd iterations after each split; empty
    cells are re-seeded from the points farthest from their codes. Returns ``(codebook, assignments, distortion)``
    with the distortion the mean squared Euclidean distance per vector. Deterministic for a seed.
    """
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] < 1:
        raise ValueError("vectors must have shape (N, D) with N >= 1")
    k = int(k)
    if k < 1 or k & (k - 1):
        raise ValueError(f"k must be a power of two, got {k}")
    if v.shape[0] < k:
        raise ValueError(f"need at least k={k} vectors, got {v.shape[0]}")
    rng = np.random.default_rng(seed)
    scale = float(v.std())
    scale = scale if scale > 0.0 else 1.0
    cb = v.mean(axis=0, keepdims=True)
    cb, asg, dist = _lloyd_iterations(v, cb, 0)
    while cb.shape[0] < k:
        direction = rng.standard_normal(cb.shape)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-300)
        delta = 1e-3 * scale * direction
        cb = np.concatenate([cb + delta, cb - delta], axis=0)
        cb, asg, dist = _lloyd_iterations(v, cb, iters)
    return cb, asg, float(dist.mean())
