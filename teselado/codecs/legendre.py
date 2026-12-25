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
from teselado.residual_coding import pop_mode, scan_layout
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


_TABLE_BITS = 20.0  # what a new distinct symbol costs in the stream's symbol table (gap and count varints)


class _StaticModel:
    """Add-one smoothed static model of integer codes: ``-log2 p`` with ``p = (count + 1) / (N + A)``.

    ``chosen`` are the codes of the current choices (they give the counts, N of them); ``universe`` are all the codes
    the candidates can produce (the alphabet, A distinct values): every symbol of the alphabet has one added count.
    ``cost(codes, own)`` prices a candidate of a patch whose current choice is ``own``: that choice is taken out of
    the counts first (a patch must not find its own codes cheap just because it chose them), and a symbol no other
    patch uses also pays ``_TABLE_BITS`` for its entry in the symbol table of the static stream.
    """

    def __init__(self, chosen, universe) -> None:
        def flat(arrays):
            if not len(arrays):
                return np.zeros(0, dtype=np.int64)
            return np.concatenate([np.asarray(a, dtype=np.int64).reshape(-1) for a in arrays])

        ch = flat(chosen)
        self.values = np.unique(np.concatenate([flat(universe), ch]))
        self._counts = np.bincount(np.searchsorted(self.values, ch), minlength=self.values.size).astype(np.float64)
        self._n = float(ch.size)

    def cost(self, codes, own) -> float:
        c = np.asarray(codes, dtype=np.int64).reshape(-1)
        if c.size == 0:
            return 0.0
        pos = np.searchsorted(self.values, c)
        cnt = self._counts[pos].copy()
        op = np.searchsorted(self.values, np.asarray(own, dtype=np.int64).reshape(-1))
        if op.size:
            ou, oc = np.unique(op, return_counts=True)
            at = np.minimum(np.searchsorted(ou, pos), ou.size - 1)
            cnt -= np.where(ou[at] == pos, oc[at], 0)
        total = self._n - op.size + self.values.size
        return float((-np.log2((cnt + 1.0) / total)).sum() + _TABLE_BITS * np.count_nonzero(cnt <= 0))


@register
class LegendreCodec(Codec):
    """Tensor Legendre polynomials on every patch (grid, latlon) or k-d leaf (mesh2d, pointcloud).

    Per patch the degree d in 0..max_degree is written in the ``side`` stream; the degree is lowered where the patch
    has fewer points than coefficients. The encoder chooses the degrees in three passes (the decoder and the stream
    layout do not depend on them):

    - pass 0 picks each patch's degree alone, with the fewest estimated bits (empirical entropy of the patch's
      coefficient codes plus that of its residual codes);
    - field-level static models are built from the codes those choices produce: one for the coefficient codes, one for
      the residual codes, one for the degrees, with probability ``(count + 1) / (N + A)`` (N the codes chosen, A the
      distinct codes any candidate can produce: add-one smoothing over the alphabet seen);
    - pass 1 re-chooses every patch's degree: a candidate costs the sum of ``-log2 p`` of its coefficient codes, its
      residual codes and its degree under those models. A patch re-choosing first takes its own current choice out of
      the counts, and a code no other patch uses also pays 20 bits for its entry in the symbol table of the static
      stream, so a patch does not find its own codes cheap for having chosen them. The models are rebuilt from pass
      1's choices and pass 2 chooses once more.

    The encoder writes pass 2's choices unless one degree on every patch is smaller in actual encoded bytes (it prices
    the ``max_degree + 1`` uniform choices with the real coder), so the codec is never larger than its own ablation.
    The per-patch entropy of pass 0 alone undercounts the cost of a few distinct coefficients and picks degrees that
    do not pay off in the shared model.

    The option ``fixed_degree`` (default None, recorded in the params only when set) forces one degree on every patch
    (lowered where needed): the ablation of the degree choice.

    Coefficients are the least-squares solution (the projection on the orthonormal basis) quantized with the step
    ``eps * sqrt(n) / 4`` for a patch of n values: an error of at most half a step in each of m orthonormal
    coefficients gives a per-value error with rms ``step * sqrt(m / n) / sqrt(12)``, about ``0.07 * eps * sqrt(m)``
    (0.36 eps for the 25 coefficients of a degree-4 square, 0.8 eps for the 125 of a degree-4 cube); the residual
    stage absorbs the rest, so the step only sets the rate and never the bound.
    """

    id = "legendre"
    bit_exact_decode = False
    residual_grid = True

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        patch = check_patch_param(params, "patch", 8, 2, 32)
        deg = check_patch_param(params, "max_degree", 4, 0, 12)
        out: dict[str, Any] = {"patch": patch, "max_degree": deg}
        if params.get("fixed_degree") is not None:
            out["fixed_degree"] = check_patch_param(params, "fixed_degree", 0, 0, deg)
        else:
            params.pop("fixed_degree", None)
        out.update(pop_mode(params))
        if params:
            raise ValueError(f"unknown legendre parameters {sorted(params)}")
        return out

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
        fixed = self._params.get("fixed_degree")
        cache: dict = {}
        patches = self._patches(domain, self._params["patch"])
        cands: list[list[tuple]] = []  # per patch: (d, coefficient codes, residual codes, fit)
        for p in patches:
            v = u[p.idx]
            step = eps * np.sqrt(p.idx.size) / 4.0
            seen = set()
            row = []
            for d in range(top + 1) if fixed is None else (fixed,):
                degs, q = self._basis(p, d, cache)
                if degs in seen:
                    continue
                seen.add(degs)
                cq = np.rint((q.T @ v) / step).astype(np.int64)
                fit = q @ (cq * step)
                row.append((d, cq, dual_quantize(v - fit, eps).reshape(-1), fit))
            cands.append(row)
        # pass 0: each patch alone; then two field-level passes under models rebuilt from the previous choices
        pick = [
            int(np.argmin([empirical_entropy_bits(c[1]) + empirical_entropy_bits(c[2]) for c in row])) for row in cands
        ]
        if fixed is None:
            for _ in range(2):
                mc, mr, md = (
                    _StaticModel([row[i][1] for row, i in zip(cands, pick)], [c[1] for row in cands for c in row]),
                    _StaticModel([row[i][2] for row, i in zip(cands, pick)], [c[2] for row in cands for c in row]),
                    _StaticModel([[row[i][0]] for row, i in zip(cands, pick)], [[c[0]] for row in cands for c in row]),
                )
                pick = [
                    int(np.argmin([mc.cost(c[1], row[i][1]) + mr.cost(c[2], row[i][2]) + md.cost([c[0]], [row[i][0]])
                                   for c in row]))
                    for row, i in zip(cands, pick)
                ]
        if fixed is None:
            pick = self._guard(cands, pick, top)
        pred = np.zeros_like(u)
        degrees: list[int] = []
        coefs: list[np.ndarray] = []
        for p, row, i in zip(patches, cands, pick):
            d, cq, _, fit = row[i]
            degrees.append(d)
            coefs.append(cq)
            pred[p.idx] = fit
        allc = np.concatenate(coefs) if coefs else np.zeros(0, dtype=np.int64)
        return [
            StreamSpec("side", "side", "ans-static", len(degrees), encode_ints(np.array(degrees, dtype=np.int64))),
            StreamSpec("symbols", "symbols", "ans-static", int(allc.size), encode_ints(allc)),
            code_residual(u, pred, eps, scan_layout(domain), self.residual_mode)[0],
        ]

    @staticmethod
    def _guard(cands, pick, top: int) -> list[int]:
        """The model-based choice, unless one degree on every patch is smaller in actual encoded bytes.

        The estimate is a greedy walk to a local optimum; the encoder also prices the ``top + 1`` uniform choices
        with the real static coder and keeps the smallest, so the codec is never larger than its own fixed-degree
        ablation (up to the side stream).
        """
        def size(choice) -> int:
            coef = np.concatenate([row[i][1] for row, i in zip(cands, choice)])
            res = np.concatenate([row[i][2] for row, i in zip(cands, choice)])
            deg = np.array([row[i][0] for row, i in zip(cands, choice)], dtype=np.int64)
            return len(encode_ints(coef)) + len(encode_ints(res)) + len(encode_ints(deg))

        options = [pick]
        for d in range(top + 1):
            options.append([max(i for i, c in enumerate(row) if c[0] <= d) for row in cands])
        return min(options, key=size)

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        pred = self._prediction(streams, domain, eps, params)
        out = decode_residual(pred, streams, eps, scan_layout(domain)).astype(dtype)
        return out.reshape(tuple(domain.shape) if domain.shape is not None else (-1,))

    def _prediction(self, streams, domain: Domain, eps: float, params) -> np.ndarray:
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
        return pred
