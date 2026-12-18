"""Builders for the learned-tokenizer tests: tiny networks, short training on synthetic fields, domains."""
from __future__ import annotations

import functools

import numpy as np

from teselado.domain import Domain

CODECS = ("vqvae", "fsq", "rfsq", "ae-predictor", "set-field")
GRID_CODECS = ("vqvae", "fsq", "rfsq", "ae-predictor")

# tiny networks keep the unit's tests fast; the architecture differs from the defaults only in size
PARAMS = {
    "vqvae": {"downsample": 4, "width": 8, "latent_dim": 8, "codebook_size": 32},
    "fsq": {"downsample": 4, "width": 8},
    "rfsq": {"downsample": 4, "width": 8},
    "ae-predictor": {"width": 16},
    "set-field": {"width": 32, "siren_width": 16, "patch": 8, "leaf": 64},
}
STEPS = {"vqvae": 80, "fsq": 80, "rfsq": 80, "ae-predictor": 220, "set-field": 500}
BATCH = {"vqvae": 4, "fsq": 4, "rfsq": 4, "ae-predictor": 16, "set-field": 24}

TRAIN_SHAPE = (37, 34)
# the autoencoder predictor needs whole blocks to beat the block-local Lorenzo predictor, and a loose bound
TRAIN_SHAPES = {"ae-predictor": (64, 64)}
RATE_EPS = {"ae-predictor": 0.2, "set-field": 0.01}
LR = {"ae-predictor": 3e-3, "set-field": 1e-3}


def wave_field(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A smooth field of three random plane waves at unit coordinates ``pts`` (N, 2)."""
    out = np.zeros(pts.shape[0])
    for _ in range(3):
        k = rng.uniform(0.5, 2.5, size=2) * rng.choice([-1.0, 1.0], size=2)
        out += rng.uniform(0.5, 1.5) * np.sin(2.0 * np.pi * (pts @ k) + rng.uniform(0.0, 6.28))
    return out + rng.uniform(-1.0, 1.0)


def unit_points(domain: Domain) -> np.ndarray:
    p = domain.points()[:, :2]
    lo, hi = p.min(axis=0), p.max(axis=0)
    return (p - lo) / np.where(hi > lo, hi - lo, 1.0)


def field_on(domain: Domain, seed: int, dtype: str = "float32", stress: bool = False) -> np.ndarray:
    """A synthetic field on ``domain``; ``stress`` adds a step, spikes and a constant region."""
    rng = np.random.default_rng(1000 + seed)
    pts = unit_points(domain)
    f = wave_field(pts, rng)
    if stress:
        f = np.where(pts[:, 0] > 0.6, f + 2.5, f)
        f = np.where(pts[:, 1] < 0.2, 0.3, f)
        spikes = rng.choice(f.size, size=min(f.size, max(3, f.size // 400)), replace=False)
        f[spikes] += rng.choice([-6.0, 6.0], size=spikes.size)
    shape = domain.shape if domain.shape is not None else (domain.n_values,)
    return f.reshape(shape).astype(dtype)


def mesh_domain(nx: int = 16, ny: int = 20) -> Domain:
    rng = np.random.default_rng(3)
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, nx), np.linspace(0.0, 1.5, ny), indexing="ij")
    pts = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1) + 0.004 * rng.standard_normal((nx * ny, 2))
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    tri = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    return Domain.mesh2d(pts, tri)


def make_domain(kind: str) -> Domain:
    if kind == "grid":
        return Domain.grid(TRAIN_SHAPE)
    if kind == "latlon":
        return Domain.latlon(np.linspace(-80, 80, 26), np.linspace(0, 350, 36))
    if kind == "mesh2d":
        return mesh_domain()
    if kind == "pointcloud":
        return Domain.pointcloud(np.random.default_rng(4).random((500, 2)))
    if kind == "grid3":
        return Domain.grid((12, 10, 9))
    if kind == "pointcloud3d":
        return Domain.pointcloud(np.random.default_rng(5).random((200, 3)))
    raise KeyError(kind)


def eps_of(x: np.ndarray, rel: float = 0.02) -> float:
    return rel * float(x.max() - x.min()) or rel


def max_ratio(decoded: np.ndarray, x: np.ndarray, eps: float) -> float:
    """The largest |decoded - x| over eps, every value scanned in float64."""
    return float(np.abs(decoded.astype(np.float64) - x.astype(np.float64)).max()) / eps


def train_fields(n: int = 8, shape=TRAIN_SHAPE) -> list[np.ndarray]:
    return [field_on(Domain.grid(shape), seed=s) for s in range(n)]


@functools.lru_cache(maxsize=None)
def trained(cid: str):
    """(codec, domain, record) trained once per session on grid fields; the state is domain-independent."""
    from teselado.codecs import get

    shape = TRAIN_SHAPES.get(cid, TRAIN_SHAPE)
    domain = Domain.grid(shape)
    codec = get(cid, **PARAMS[cid])
    lr = LR.get(cid, 2e-3)
    record = codec.fit(train_fields(8, shape), domain, steps=STEPS[cid], batch=BATCH[cid], lr=lr, warmup=50, seed=0,
                       eval_every=250)
    return codec, domain, record


def measure_peak_cuda(cid: str, steps: int = 4) -> int:
    """Peak CUDA bytes of a few training steps of the default configuration of ``cid`` (batch, crop and width)."""
    import torch

    import teselado.learned  # noqa: F401  (registers the codecs)
    from teselado.codecs import get

    domain = Domain.grid((128, 160))
    fields = [field_on(domain, seed=s) for s in range(6)]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    codec = get(cid)
    codec.fit(fields, domain, steps=steps, warmup=2, eval_every=steps, device="cuda", precision="fp32")
    return int(torch.cuda.max_memory_allocated())
