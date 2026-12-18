"""Patch codec on tensor Legendre polynomials: per-patch degree, quantized coefficients, error-bounded residual."""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from numpy.polynomial import legendre

from teselado.codecs.base import Codec, register
from teselado.codecs.residual import check_patch_param, code_residual, decode_residual
from teselado.description import StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints, empirical_entropy_bits, encode_ints
from teselado.quantize import dual_quantize
from teselado.tree import KdTree


def _orthonormal_design(pts: np.ndarray, degs: tuple[int, ...]) -> np.ndarray:
    """Orthonormal basis (n, m) of the tensor Legendre polynomials of per-axis degrees ``degs`` at the points.

    Columns are the products of one Legendre polynomial per axis, orthonormalized by modified Gram-Schmidt in a fixed
    order (twice, for stability): the sign of every column is fixed by construction, so encoder and decoder agree on
    any platform. A column that is numerically dependent on the earlier ones becomes zero (its coefficient is 0).
    """
    vand = [legendre.legvander(pts[:, a], degs[a]) for a in range(pts.shape[1])]
    cols = []
    for e in product(*[range(d + 1) for d in degs]):
        c = vand[0][:, e[0]].copy()
        for a in range(1, len(e)):
            c = c * vand[a][:, e[a]]
        cols.append(c)
    q = np.zeros((pts.shape[0], len(cols)))
    for j, v in enumerate(cols):
        w = v.copy()
        scale = float(np.linalg.norm(v))
        for _ in range(2):
            if j:
                w -= q[:, :j] @ (q[:, :j].T @ w)
        nrm = float(np.linalg.norm(w))
        if scale > 0.0 and nrm > 1e-10 * scale:
            q[:, j] = w / nrm
    return q


class _Patch:
    """Flat value indices of a patch, its points mapped to [-1, 1]^d and the per-axis cap on the degree."""

    __slots__ = ("idx", "pts", "caps", "key")

    def __init__(self, idx, pts, caps, key):
        self.idx, self.pts, self.caps, self.key = idx, pts, caps, key


def _axis_points(n: int) -> np.ndarray:
    return np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)


def _scattered_cap(n: int, dim: int) -> int:
    c = 0
    while (c + 2) ** dim <= n:
        c += 1
    return c


@register
class LegendreCodec(Codec):
    """Tensor Legendre polynomials on every patch (grid, latlon) or k-d leaf (mesh2d, pointcloud).

    Per patch the degree d in 0..max_degree is the one with the fewest estimated bits (empirical entropy of the
    coefficient codes plus that of the residual codes) and is written in the ``side`` stream; the degree is lowered
    where the patch has fewer points than coefficients. Coefficients are the least-squares solution (the projection on
    the orthonormal basis) quantized with the step ``eps * sqrt(n) / 4`` for a patch of n values: an error of at most
    half a step in each of m orthonormal coefficients gives a per-value error with rms
    ``step * sqrt(m / n) / sqrt(12)``,
    about ``0.07 * eps * sqrt(m)`` (0.36 eps for the 25 coefficients of a degree-4 square, 0.8 eps for the 125 of a
    degree-4 cube); the residual stage absorbs the rest, so the step only sets the rate and never the bound.
    """

    id = "legendre"
    bit_exact_decode = False

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        patch = check_patch_param(params, "patch", 8, 2, 32)
        deg = check_patch_param(params, "max_degree", 4, 0, 12)
        if params:
            raise ValueError(f"unknown legendre parameters {sorted(params)}")
        return {"patch": patch, "max_degree": deg}

    # geometry ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _patches(domain: Domain, patch: int) -> list[_Patch]:
        out: list[_Patch] = []
        if domain.shape is not None:
            shape = tuple(domain.shape)
            flat = np.arange(domain.n_values, dtype=np.int64).reshape(shape)
            for corner in product(*[range(0, n, patch) for n in shape]):
                sl = tuple(slice(c, min(c + patch, n)) for c, n in zip(corner, shape))
                sizes = tuple(s.stop - s.start for s in sl)
                mesh = np.meshgrid(*[_axis_points(n) for n in sizes], indexing="ij")
                pts = np.stack([m.reshape(-1) for m in mesh], axis=1)
                out.append(_Patch(flat[sl].reshape(-1), pts, tuple(n - 1 for n in sizes), ("grid", sizes)))
            return out
        coords = domain.points()
        for idx in KdTree(coords, leaf_size=patch * patch).leaves():
            sub = coords[idx]
            lo = sub.min(axis=0)
            ext = sub.max(axis=0) - lo
            pts = np.zeros_like(sub)
            for a in range(sub.shape[1]):
                if ext[a] > 0:
                    pts[:, a] = 2.0 * (sub[:, a] - lo[a]) / ext[a] - 1.0
            cap = _scattered_cap(idx.size, sub.shape[1])
            out.append(_Patch(idx, pts, (cap,) * sub.shape[1], None))
        return out

    @staticmethod
    def _basis(p: _Patch, d: int, cache: dict) -> tuple[tuple[int, ...], np.ndarray]:
        degs = tuple(min(d, c) for c in p.caps)
        if p.key is None:
            return degs, _orthonormal_design(p.pts, degs)
        key = (p.key, degs)
        if key not in cache:
            cache[key] = _orthonormal_design(p.pts, degs)
        return degs, cache[key]

    # codec ------------------------------------------------------------------------------------------------------
    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        u = x.astype(np.float64).reshape(-1)
        top = self._params["max_degree"]
        cache: dict = {}
        pred = np.zeros_like(u)
        degrees: list[int] = []
        coefs: list[np.ndarray] = []
        for p in self._patches(domain, self._params["patch"]):
            v = u[p.idx]
            step = eps * np.sqrt(p.idx.size) / 4.0
            seen = set()
            best = None
            for d in range(top + 1):
                degs, q = self._basis(p, d, cache)
                if degs in seen:
                    continue
                seen.add(degs)
                cq = np.rint((q.T @ v) / step).astype(np.int64)
                fit = q @ (cq * step)
                bits = empirical_entropy_bits(cq) + empirical_entropy_bits(dual_quantize(v - fit, eps))
                if best is None or bits < best[0]:
                    best = (bits, d, cq, fit)
            _, d, cq, fit = best
            degrees.append(d)
            coefs.append(cq)
            pred[p.idx] = fit
        allc = np.concatenate(coefs) if coefs else np.zeros(0, dtype=np.int64)
        return [
            StreamSpec("side", "side", "ans-static", len(degrees), encode_ints(np.array(degrees, dtype=np.int64))),
            StreamSpec("symbols", "symbols", "ans-static", int(allc.size), encode_ints(allc)),
            code_residual(u, pred, eps)[0],
        ]

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        for name in ("side", "symbols", "residual"):
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
        patches = self._patches(domain, params["patch"])
        degrees = decode_ints(streams["side"], len(patches))
        if degrees.size and (degrees.min() < 0 or degrees.max() > params["max_degree"]):
            raise ValueError("a patch degree lies outside 0..max_degree")
        cache: dict = {}
        bases = [self._basis(p, int(d), cache) for p, d in zip(patches, degrees)]
        total = sum(q.shape[1] for _, q in bases)
        allc = decode_ints(streams["symbols"], total)
        pred = np.zeros(domain.n_values)
        pos = 0
        for p, (_, q) in zip(patches, bases):
            c = allc[pos : pos + q.shape[1]]
            pos += q.shape[1]
            pred[p.idx] = q @ (c * (eps * np.sqrt(p.idx.size) / 4.0))
        out = decode_residual(pred, streams, eps).astype(dtype)
        return out.reshape(tuple(domain.shape) if domain.shape is not None else (-1,))
