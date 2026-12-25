"""Shared builders for the established-codec tests: domains, fields, fitted codecs."""
from __future__ import annotations

import numpy as np
from field_helpers import smooth_field

from teselado.codecs import NotApplicableError, get
from teselado.domain import Domain

EXTERNAL = ["sz3", "zfp", "sperr"]
PATCH = ["patch-pca", "shape-gain-vq", "legendre"]
ALL = ["zstd", *EXTERNAL, *PATCH]
GRID_ONLY = ("patch-pca", "shape-gain-vq")

# small codebook and few components keep the unit's tests fast
PARAMS = {"shape-gain-vq": {"codebook_bits": 5}}


def mesh_domain(nx: int = 18, ny: int = 22) -> Domain:
    """A structured triangle mesh with jittered vertices."""
    rng = np.random.default_rng(3)
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, nx), np.linspace(0.0, 1.5, ny), indexing="ij")
    pts = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1)
    pts += 0.004 * rng.standard_normal(pts.shape)
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    tri = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    return Domain.mesh2d(pts, tri)


def cloud_domain(n: int = 700, dim: int = 2) -> Domain:
    rng = np.random.default_rng(4)
    return Domain.pointcloud(rng.random((n, dim)))


def make_domain(kind: str) -> Domain:
    if kind == "grid1":
        return Domain.grid((1000,))
    if kind == "grid2":
        return Domain.grid((128, 96))
    if kind == "grid2-ragged":
        return Domain.grid((125, 93))
    if kind == "grid3":
        return Domain.grid((20, 18, 17))
    if kind == "latlon":
        return Domain.latlon(np.linspace(-80, 80, 45), np.linspace(0, 354, 60))
    if kind == "mesh2d":
        return mesh_domain()
    if kind == "pointcloud":
        return cloud_domain()
    if kind == "pointcloud3d":
        return cloud_domain(500, 3)
    raise KeyError(kind)


def field_for(domain: Domain, seed: int = 0, noise: float = 0.01, dtype: str = "float64") -> np.ndarray:
    rng = np.random.default_rng(100 + seed)
    if domain.shape is not None:
        return smooth_field(domain.shape, rng, noise=noise, dtype=dtype)
    p = domain.points()
    f = np.zeros(p.shape[0])
    for k in range(p.shape[1]):
        f += np.sin(2.0 * np.pi * (k + 1.5) * p[:, k]) + 0.5 * np.cos(7.0 * p[:, k] + k)
    f += noise * rng.standard_normal(f.shape)
    return f.astype(dtype)


def fitted(codec_id: str, domain: Domain, **params):
    """A codec ready to encode on ``domain``: trainable ones are fitted on smooth training fields of that domain."""
    codec = get(codec_id, **{**PARAMS.get(codec_id, {}), **params})
    if getattr(codec, "trainable", False):
        samples = [field_for(domain, seed=s) for s in range(1, 5)]
        codec.fit(samples, domain, seed=0)
    return codec


def applicable(codec_id: str, domain: Domain) -> bool:
    if codec_id in GRID_ONLY and domain.kind not in ("grid", "latlon"):
        return False
    if codec_id == "sperr" and (domain.shape is None or len(domain.shape) < 2 or min(domain.shape) < 2):
        return False
    return True


def max_error(codec, desc, domain, x) -> float:
    y = codec.decode(desc, domain)
    assert y.dtype == x.dtype and y.shape == x.shape
    return float(np.abs(y.astype(np.float64) - x.astype(np.float64)).max())


__all__ = [
    "ALL", "EXTERNAL", "PATCH", "GRID_ONLY", "NotApplicableError", "make_domain", "field_for", "fitted", "applicable",
    "max_error", "mesh_domain", "cloud_domain",
]
