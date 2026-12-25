"""Certified conservative recovery: a pointwise bound and region integrals that hold on every decoder platform whose
base reconstruction is within the tolerance ``delta`` of the encoder's (a learned base written in single precision is
only known to be so on the machine that wrote it: docs/architecture.md, decoder platforms).

An error-bounded base codec holds ``|v - u| <= eps_q`` but not the integral of a quantity over a region. The
``certified`` codec wraps any registered base codec as follows.

* The region integrals ``m_k = sum_{i in k} w_i u_i`` are quantized with step ``2 tau'`` and transmitted
  (``tau' = tau`` less the margin that the decoder tolerance ``delta`` and the arithmetic guards need).
* The base runs at ``eps_q = eps - b - delta - slack`` with ``b = beta * eps``.
* The decoder projects the base reconstruction ``v0`` onto the integral constraints inside a box of half-width ``b``
  around it: ``v_i = v0_i + clip(lambda_k, -b_i, b_i)`` with ``sum_{i in k} w_i clip(lambda_k, -b_i, b_i) = r_k`` and
  ``r_k = m_hat_k - sum_{i in k} w_i v0_i``. Whatever multiplier a platform computes, the clip keeps
  ``|v_i - v0_i| <= b``, so ``|v_i - u_i| <= eps_q + b + delta <= eps``; the integrals are exact whenever the region
  is feasible (``|r_k| <= sum_{i in k} w_i b_i - delta W_k``).
* The encoder makes every region feasible by local refinement: levels 1 to 3 re-code the residual ``u - v0`` of the
  region at ``eps_q / 4**level``; a region that is still infeasible stores its values exactly (level 4).
* Before returning, the encoder decodes in the same process and checks the bound and every integral; a failure raises
  RuntimeError naming the value or the region.

With ``functionals=3`` the constraints are the integral and the two first moments about the weighted centroid
(``phi = (1, x - xbar_k, y - ybar_k)`` on the first two coordinates of ``domain.points()``); the moment functionals use
the tolerance ``tau' L_k`` with ``L_k = sqrt(sum_i w_i ((x_i - xbar)**2 + (y_i - ybar)**2) / W_k)`` the weighted
radius of region k (1 when the region is a single point), and are quantized with step ``2 tau' L_k``.

With ``offsets=K`` (a base that quantizes values on a uniform grid, ``Codec.value_grid``) every region takes the
grid offset ``j_k * 2 eps_q / K`` among K that makes the base's weighted region-mean rounding error smallest, the base
codes the field minus that piecewise-constant shift, and the decoder adds it back; ``j_k`` is transmitted
(``offsets`` stream, log2 K bits a region at most before entropy coding). The base error is unchanged, so the
bound holds as before, and the region-mean error that decides whether a region needs refinement is cut.

**The offset mechanism** (``mechanism="offset"``, the default where it applies) holds the region integrals without any
projection. The base runs at ``eps_q = eps - delta - slack``; its reconstruction is ``p + s q`` with ``s = 2 eps_q``,
q the codes of its residual (``Codec.residual_grid``). Every region takes one offset o among
``K = floor(eps_q W_max / tau') + 1`` (:mod:`teselado.offsets`), the residual is re-coded as
``q = rint((u - p - o) / s)`` and the decoder computes ``p + (s q + o)``. The bound is unchanged, and some offset keeps
every region integral within ``tau'``: the errors over the K offsets average at most ``s W / (2K) <= tau'`` in magnitude
and grow by at most ``s W / K <= 2 tau'`` from one offset to the next, so they cannot jump over the band
``[-tau', tau']``. No targets are transmitted, the base bound is not tightened and nothing is refined. The projection,
described above, stays for three functionals, for a base without a residual grid and for more than 4096 offsets.

With ``anchor="means"`` the description first carries the region means quantized with step ``2 b``; the base codec
then codes the field minus that piecewise-constant anchor, so the description no longer pays for the base codec's
frozen errors on a near-constant background. ``anchor="auto"`` keeps whichever of ``"none"`` and ``"means"`` is smaller.
"""
from __future__ import annotations

import hashlib
import math
import numbers
from contextlib import contextmanager
from typing import Any, Callable

import numpy as np

from teselado.codecs.base import _REGISTRY, Codec, EscapeCoder, check_input, get, register
from teselado.description import Description, DescriptionError, StreamSpec, make_description, make_header
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints, get_varint, put_varint
from teselado.offsets import OFFSET_LIMIT, choose, offset_count, offset_of, offsets_stream, read_offsets
from teselado.residual_coding import header_params, read_params
from teselado.tree import KdTree

_EPS64 = 2.220446049250313e-16
_WEIGHTS_KIND = {"grid": "cell-volume", "latlon": "cos-latitude", "mesh2d": "lumped-area", "pointcloud": "given"}
AUTO_BETAS = (0.02, 0.035, 0.05, 0.08, 0.12, 0.16)  # the box shares the encoder tries when beta is "auto"
OFFSET_COUNTS = (1, 2, 4, 8, 16, 32)  # the grid offsets a region can take (K = 1: none)
AUTO_OFFSETS = (1, 16)  # what ``offsets="auto"`` tries on a base that quantizes on a value grid
MAX_LEVEL = 3  # refinement levels 1..3; level 4 in the ``refine`` stream marks a region stored exactly
EXACT = MAX_LEVEL + 1
MECHANISMS = ("auto", "offset", "projection")
MAX_OFFSETS = 4096  # ``mechanism="auto"`` takes the projection above this many offsets


class _Resolved(str):
    """A value a codec chose itself, as ``params`` reports it: passed back to a constructor it counts as not given."""


def _asked(value: Any) -> Any:
    return None if isinstance(value, _Resolved) else value


# regions -----------------------------------------------------------------------------------------------------------
def regions_for(domain: Domain, kind: str = "blocks", block: int = 16, labels=None) -> tuple[np.ndarray, int]:
    """Labels (int64, one per value) and the number of regions.

    ``blocks`` (and ``leaves``, the same request): blocks of ``block`` cells per axis for grids and latitude-longitude
    grids (C order of the blocks), the leaves of ``KdTree(points, leaf_size=block * block)`` for meshes and point
    clouds. ``given``: the caller's labels, validated to be integers 0..R-1 with every region non-empty.
    """
    if kind not in ("blocks", "leaves", "given"):
        raise ValueError(f"regions must be 'blocks', 'leaves' or 'given', got {kind!r}")
    n = domain.n_values
    if kind == "given":
        if labels is None:
            raise ValueError("regions 'given' needs the labels")
        lab = np.asarray(labels)
        if lab.dtype.kind not in "iu":
            raise ValueError(f"labels must be integers, got {lab.dtype}")
        if lab.size != n:
            raise ValueError(f"labels have {lab.size} entries, the domain has {n} values")
        lab = lab.reshape(-1).astype(np.int64)
        if lab.min() < 0:
            raise ValueError("labels must be non-negative")
        count = int(lab.max()) + 1
        empty = np.flatnonzero(np.bincount(lab, minlength=count) == 0)
        if empty.size:
            raise ValueError(f"labels must cover 0..{count - 1}; region {int(empty[0])} is empty")
        return lab, count
    if labels is not None:
        raise ValueError("labels are only used with regions 'given'")
    block = int(block)
    if block < 1:
        raise ValueError(f"block must be at least 1, got {block}")
    if domain.kind in ("grid", "latlon"):
        shape = tuple(domain.shape)
        nb = tuple(-(-s // block) for s in shape)
        idx = np.unravel_index(np.arange(n, dtype=np.int64), shape)
        lab = np.ravel_multi_index(tuple(i // block for i in idx), nb).astype(np.int64)
        return lab, int(np.prod(nb))
    leaves = KdTree(domain.points(), leaf_size=block * block).leaves()
    lab = np.empty(n, dtype=np.int64)
    for k, leaf in enumerate(leaves):
        lab[leaf] = k
    return lab, len(leaves)


def _moments(phi: np.ndarray, w: np.ndarray, labels: np.ndarray, n_regions: int, v: np.ndarray) -> np.ndarray:
    """``sum_{i in k} w_i phi_j(x_i) v_i`` as an (R, K) array."""
    out = np.empty((n_regions, phi.shape[1]), dtype=np.float64)
    for j in range(phi.shape[1]):
        out[:, j] = np.bincount(labels, weights=w * phi[:, j] * v, minlength=n_regions)
    return out


def _functionals(coords, w, labels, n_regions, k_func):
    """(phi (n, K), L (R,)): the functionals of every value and the weighted radius of every region."""
    n = w.size
    if k_func == 1:
        return np.ones((n, 1), dtype=np.float64), np.ones(n_regions, dtype=np.float64)
    if k_func != 3:
        raise ValueError(f"functionals must be 1 or 3, got {k_func}")
    if coords is None:
        raise ValueError("functionals=3 needs the coordinates of the values")
    c = np.asarray(coords, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != n or c.shape[1] < 2:
        raise ValueError("functionals=3 needs coordinates of shape (n, d) with d >= 2 (the domain needs two axes)")
    wk = np.bincount(labels, weights=w, minlength=n_regions)
    safe = np.where(wk > 0, wk, 1.0)
    xb = np.bincount(labels, weights=w * c[:, 0], minlength=n_regions) / safe
    yb = np.bincount(labels, weights=w * c[:, 1], minlength=n_regions) / safe
    dx, dy = c[:, 0] - xb[labels], c[:, 1] - yb[labels]
    rad = np.sqrt(np.bincount(labels, weights=w * (dx * dx + dy * dy), minlength=n_regions) / safe)
    rad = np.where(rad > 0, rad, 1.0)
    return np.stack([np.ones(n), dx, dy], axis=1), rad


# projection --------------------------------------------------------------------------------------------------------
def _solve_k1(r: np.ndarray, w: np.ndarray, labels: np.ndarray, n_regions: int, box: np.ndarray) -> np.ndarray:
    """Per region the lambda with ``sum w clip(lambda, -b, b) = r`` (saturating at the box edge when out of reach).

    Exact: for ``r >= 0`` the root ``mu`` solves ``sum w min(mu, b) = |r|``, a piecewise linear function whose
    breakpoints are the sorted ``b``; the segment holding the root comes from one cumulative sum over the values
    sorted by (region, b), with no loop over regions or values.
    """
    sign = np.where(r < 0, -1.0, 1.0)
    t = np.abs(r)
    order = np.lexsort((box, labels))
    lab, b, ww = labels[order], box[order], w[order]
    counts = np.bincount(labels, minlength=n_regions)
    starts = np.cumsum(counts) - counts
    wtot = np.bincount(labels, weights=w, minlength=n_regions)
    cw, cwb = np.cumsum(ww), np.cumsum(ww * b)
    off_w = np.where(starts > 0, cw[np.maximum(starts - 1, 0)], 0.0)
    off_b = np.where(starts > 0, cwb[np.maximum(starts - 1, 0)], 0.0)
    wc = cw - off_w[lab]  # weight of the entries up to and including this one, within its region
    a = cwb - off_b[lab]
    f = a + b * (wtot[lab] - wc)  # f(mu) at the breakpoint b_j
    hit = np.flatnonzero(f >= t[lab])
    mu = np.zeros(n_regions, dtype=np.float64)
    reached = np.zeros(n_regions, dtype=bool)
    if hit.size:
        regions, first = np.unique(lab[hit], return_index=True)
        j = hit[first]
        has_prev = j > starts[regions]
        jp = np.maximum(j - 1, 0)
        f_prev = np.where(has_prev, f[jp], 0.0)
        b_prev = np.where(has_prev, b[jp], 0.0)
        wc_prev = np.where(has_prev, wc[jp], 0.0)
        slope = wtot[regions] - wc_prev
        step = np.where(slope > 0, (t[regions] - f_prev) / np.where(slope > 0, slope, 1.0), 0.0)
        mu[regions] = np.minimum(b_prev + np.maximum(step, 0.0), b[j])
        reached[regions] = True
    last = np.flatnonzero(counts > 0)
    top = np.zeros(n_regions, dtype=np.float64)
    top[last] = b[starts[last] + counts[last] - 1]  # the largest box of the region
    mu = np.where(reached, mu, top)
    return sign * mu


def _newton_region(P, ww, bb, r, max_iter=50):
    """Semismooth Newton with Armijo backtracking on one region; returns (lambda, scaled residual, iterations)."""
    k_func = P.shape[1]
    scale = (ww * bb) @ np.abs(P)
    scale = np.where(scale > 0, scale, 1.0)
    wk = float(ww.sum())
    lam = np.zeros(k_func)

    def resid(lm):
        return P.T @ (ww * np.clip(P @ lm, -bb, bb)) - r

    g = resid(lam)
    nrm = float(np.max(np.abs(g) / scale))
    it = 0
    while it < max_iter and nrm > 1e-12:
        it += 1
        active = np.abs(P @ lam) < bb
        pa = P[active]
        jac = (pa.T * ww[active]) @ pa + 1e-12 * wk * np.eye(k_func)
        try:
            d = np.linalg.solve(jac, g)
        except np.linalg.LinAlgError:
            d = np.linalg.lstsq(jac, g, rcond=None)[0]
        alpha = 1.0
        accepted = False
        while alpha > 1e-10:
            new = lam - alpha * d
            gn = resid(new)
            nn = float(np.max(np.abs(gn) / scale))
            if nn <= (1.0 - 1e-4 * alpha) * nrm:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        lam, g, nrm = new, gn, nn
    return lam, nrm, it


def _solve_newton(phi, w, labels, n_regions, box, r):
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels, minlength=n_regions)
    ends = np.cumsum(counts)
    lam = np.zeros((n_regions, phi.shape[1]))
    res = np.zeros(n_regions)
    iters = 0
    for k in range(n_regions):
        if counts[k] == 0:
            continue
        sl = order[ends[k] - counts[k] : ends[k]]
        lam[k], res[k], it = _newton_region(phi[sl], w[sl], box[sl], r[k])
        iters = max(iters, it)
    return lam, res, iters


def _check_projection_inputs(v0, w, labels, n_regions, targets, box, k_func):
    v0 = np.asarray(v0, dtype=np.float64).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    box = np.asarray(box, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim == 1:
        targets = targets[:, None]
    n = v0.size
    if not (w.size == n and labels.size == n and box.size == n):
        raise ValueError("v0, w, labels and box must have the same length")
    if targets.shape != (n_regions, k_func):
        raise ValueError(f"targets must have shape ({n_regions}, {k_func}), got {targets.shape}")
    if box.size and box.min() < 0:
        raise ValueError("box half-widths must be non-negative")
    return v0, w, labels.astype(np.int64, copy=False), targets, box


def project(
    v0, w, labels, n_regions, targets, box, functionals=1, coords=None, _perturb: Callable | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Project ``v0`` onto the functionals ``targets`` (R, K) of every region inside the box.

    ``v = v0 + clip(phi^T lambda_k, -box, box)`` with ``lambda_k`` the root of the region's functional equations: the
    KKT point of ``min sum w (v - v0)**2`` under the constraints and the box. K = 1 is solved exactly and vectorised
    over regions; K = 3 by semismooth Newton (at most 50 iterations, scaled tolerance 1e-12). A region whose target
    is out of reach saturates at the box edge. Returns ``(v, lambda (R, K), iterations)``; ``_perturb`` is a test hook
    called as ``_perturb("lambda", lam)`` before the multiplier is applied.
    """
    v0, w, labels, targets, box = _check_projection_inputs(v0, w, labels, n_regions, targets, box, functionals)
    phi, _ = _functionals(coords, w, labels, n_regions, functionals)
    r = targets - _moments(phi, w, labels, n_regions, v0)
    if functionals == 1:
        lam = _solve_k1(r[:, 0], w, labels, n_regions, box)[:, None]
        iters = 1
    else:
        lam, _, iters = _solve_newton(phi, w, labels, n_regions, box, r)
    if _perturb is not None:
        lam = np.asarray(_perturb("lambda", lam), dtype=np.float64)
    shift = np.clip(np.einsum("ij,ij->i", phi, lam[labels]), -box, box)
    return v0 + shift, lam, int(iters)


def feasible(v0, w, labels, n_regions, targets, box, delta, functionals=1, coords=None) -> np.ndarray:
    """Boolean mask of the regions whose targets the projection reaches with a margin of ``delta`` on every box.

    A region is feasible when the projection with every positive half-width reduced by ``delta`` still meets the
    targets; for K = 1 that is ``|r_k| <= sum_{i in k} w_i max(b_i - delta, 0)`` for the positive ``b_i``.
    """
    v0, w, labels, targets, box = _check_projection_inputs(v0, w, labels, n_regions, targets, box, functionals)
    box_eff = np.where(box > 0, np.maximum(box - float(delta), 0.0), 0.0)
    phi, _ = _functionals(coords, w, labels, n_regions, functionals)
    r = targets - _moments(phi, w, labels, n_regions, v0)
    if functionals == 1:
        cap = np.bincount(labels, weights=w * box_eff, minlength=n_regions)
        return np.abs(r[:, 0]) <= cap
    _, res, _ = _solve_newton(phi, w, labels, n_regions, box_eff, r)
    return res <= 1e-9


# parameters and budget ---------------------------------------------------------------------------------------------
def _make_base(base: str, base_params: dict[str, Any]) -> Codec:
    """An instance of the base codec. A trained base's ``state_sha256`` is a record, not a constructor parameter: it is
    checked by the base itself at decode, against the state its instance holds."""
    return get(base, **{k: v for k, v in base_params.items() if k != "state_sha256"})


def _with_state(params: dict[str, Any], given: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    if given.get("state_sha256") is not None:
        out["state_sha256"] = given["state_sha256"]
    return out


def _wrapper_prefixes(base_prefixes, anchor_specs) -> list[dict[str, Any]]:
    """The base's prefixes as the wrapper's: the anchor stream, when there is one, leads, so each prefix needs one
    stream more and its bits grow by the anchor's. The base's bound still holds: the anchor adds back exactly what the
    base was given to subtract."""
    lead = len(anchor_specs)
    bits = 8 * sum(len(sp.data) for sp in anchor_specs)
    return [{**p, "streams": p["streams"] + lead, "bits": p["bits"] + bits} for p in base_prefixes]


def _codec_class(codec_id: str):
    """The registered codec class of an id, or None."""
    try:
        return type(get(codec_id))
    except (KeyError, ValueError, TypeError):
        return None


def _take(params: dict[str, Any], name: str, default: Any) -> Any:
    return params.pop(name, default)


def _num(value: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo=False, strict_hi=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    v = float(value)
    if lo is not None and (v <= lo if strict_lo else v < lo):
        raise ValueError(f"{name} must be {'above' if strict_lo else 'at least'} {lo}, got {v}")
    if hi is not None and (v >= hi if strict_hi else v > hi):
        raise ValueError(f"{name} must be {'below' if strict_hi else 'at most'} {hi}, got {v}")
    return v


def _int(value: Any, name: str, lo: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < lo:
        raise ValueError(f"{name} must be an integer of at least {lo}, got {value!r}")
    return int(value)


def _over_limit(k: int, eps_q: float, w_max: float, tau_p: float | None, margin: float, given: int | None,
                way_out: str) -> ValueError:
    """The refusal of more than ``OFFSET_LIMIT`` offsets: the count this tau needs and the smallest tau the limit
    serves (``tau_p`` None: the caller gave no tau, only a count)."""
    text = f"{k} offsets is above the limit of {OFFSET_LIMIT}"
    if given is not None:
        text = f"offset_count {given} is above the limit of {OFFSET_LIMIT}"
    if tau_p is not None:
        served = (eps_q * w_max / OFFSET_LIMIT * (1 + 1e-9) + margin) * (1 + 1e-12)
        text += (
            f"; this tau needs {offset_count(eps_q, w_max, tau_p)} offsets, and a tau of at least {served!r} is served "
            "by the limit"
        )
    return ValueError(text + way_out)


def _slacks(dtype: np.dtype, vmin: float, vmax: float, eps: float, delta: float, n_max: int) -> tuple[float, float]:
    """(value slack, integral slack per unit weight) beyond ``delta``: the rounding to the source dtype and the
    arithmetic of the projection and of the integrals, so the guarantees survive float arithmetic."""
    mag = max(abs(vmin), abs(vmax)) + eps
    cast = 2.0**-24 * mag if dtype == np.dtype("float32") else 0.0
    return cast + 8 * _EPS64 * mag, cast + (n_max + 8) * _EPS64 * mag


def _default_delta(eps: float, span: float) -> float:
    # The brief gives min(1e-6 span, 0.01 eps); with tau = 0.01 eps W_k that equals tau / W at eps = 1e-4 span and the
    # tolerance condition tau > delta W fails, so the cap on eps is 1e-3 (recorded in the engine report).
    return min(1e-6 * span, 1e-3 * eps)


class _Plan:
    """Everything the encoder and the decoder derive identically from the header and the domain."""

    def __init__(self, params, domain, dtype, vmin, vmax, eps, tau, labels, kind, *, beta=0.0, boxed=True):
        self.domain, self.dtype, self.eps, self.tau = domain, dtype, float(eps), float(tau)
        self.kind = kind
        self.labels, self.n_regions = regions_for(domain, kind, params["block"], labels)
        self.w = domain.weights()
        self.wk = np.bincount(self.labels, weights=self.w, minlength=self.n_regions)
        if not (self.wk > 0).all():
            raise ValueError(f"region {int(np.flatnonzero(self.wk <= 0)[0])} has no positive weight")
        self.w_max = float(self.wk.max())
        self.counts = np.bincount(self.labels, minlength=self.n_regions)
        self.n_max = int(self.counts.max())
        self.order = np.argsort(self.labels, kind="stable")  # the values of region k, ascending, from starts[k]
        self.starts = np.cumsum(self.counts) - self.counts
        self.delta = float(params["delta"])
        self.k_func = int(params.get("functionals", 1))
        self.b = beta * self.eps if boxed else 0.0
        self.slack_val, self.slack_int = _slacks(dtype, vmin, vmax, self.eps, self.delta, self.n_max)
        self.eps_q = self.eps - self.b - self.delta - self.slack_val if boxed else self.eps
        if boxed and not self.eps_q > 0:
            raise ValueError(
                f"eps must exceed the box (beta*eps = {self.b:.3g}) plus the decoder tolerance and the arithmetic "
                f"guards ({self.delta + self.slack_val:.3g}); lower beta or delta"
            )
        self.tau_p = self.tau - (self.delta + self.slack_int) * self.w_max
        if not self.tau_p > 0:
            raise ValueError(
                f"tau {self.tau:.3g} must exceed the decoder tolerance times the largest region weight "
                f"(delta {self.delta:.3g} + guards {self.slack_int:.3g}) * {self.w_max:.3g}; raise tau or lower delta"
            )
        coords = domain.points() if self.k_func == 3 else None
        self.phi, self.rad = _functionals(coords, self.w, self.labels, self.n_regions, self.k_func)
        self.coords = coords
        scale = np.stack([np.ones(self.n_regions)] + [self.rad] * (self.k_func - 1), axis=1)
        self.steps = 2.0 * self.tau_p * scale  # (R, K): quantization step of every functional
        self.tol = self.tau_p * scale

    def moments(self, v):
        return _moments(self.phi, self.w, self.labels, self.n_regions, v)


def _cat(parts) -> np.ndarray:
    return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, dtype=np.int64)


def _check_codes(m, steps):
    scaled = np.abs(m / steps)
    if scaled.size and not float(scaled.max()) <= 2.0**52:
        raise ValueError("tau is too small for the integrals of this field to be coded in float64")
    return np.rint(m / steps).astype(np.int64)


def _pack_targets(q: np.ndarray, pred: np.ndarray | None, mode: str) -> StreamSpec:
    sym = q - pred if mode == "base" else np.diff(q, axis=0, prepend=0)
    return StreamSpec("targets", "side", "ans-static", int(sym.size), encode_ints(sym.reshape(-1)))


def _unpack_targets(data: bytes, n_regions: int, k_func: int, pred: np.ndarray, mode: str) -> np.ndarray:
    sym = decode_ints(data, n_regions * k_func).reshape(n_regions, k_func)
    return sym + pred if mode == "base" else np.cumsum(sym, axis=0, dtype=np.int64)


class _AnchorRefused(ValueError):
    """The mean anchor cannot be built for this input (``anchor="auto"`` then skips it)."""


class _OffsetsRefused(_AnchorRefused):
    """The base cannot code the offset-shifted field (``offsets="auto"`` then skips the shifted trial)."""


def _offset_table(step: float, k: int) -> np.ndarray:
    """The K grid offsets ``j * step / K`` of a base whose value grid has the spacing ``step`` (float64)."""
    return np.arange(k, dtype=np.float64) * step / k


def _choose_offsets(
    x1: np.ndarray, w: np.ndarray, labels: np.ndarray, n_regions: int, step: float, k: int
) -> np.ndarray:
    """Per region the index ``j`` (0..K-1) of the grid offset with the smallest weighted region-mean rounding error.

    The base reconstructs ``step * rint((x1 - o_j) / step) + o_j`` on the field shifted by ``o_j``; its error there is
    ``e_j`` and the region's mean error ``E[k, j] = sum_{i in k} w_i e_j[i]``. The smallest ``|E|`` wins, the smallest
    ``j`` on a tie.
    """
    table = _offset_table(step, k)
    err = np.empty((n_regions, k), dtype=np.float64)
    for j in range(k):
        e = step * np.rint((x1 - table[j]) / step) + table[j] - x1
        err[:, j] = np.bincount(labels, weights=w * e, minlength=n_regions)
    return np.argmin(np.abs(err), axis=1).astype(np.int64)


def _offset_field(j: np.ndarray, labels: np.ndarray, step: float, k: int) -> np.ndarray:
    """The piecewise-constant offset ``o_{j_k}`` of every value, in float64."""
    return _offset_table(step, k)[j][labels]


def _add_back(dec: np.ndarray, anchor: np.ndarray | None, offset: np.ndarray | None) -> np.ndarray:
    """The base reconstruction plus the offset field, then plus the anchor field (one expression for both sides)."""
    v = dec
    if offset is not None:
        v = offset + v
    if anchor is not None:
        v = anchor + v
    return v


def _anchor_shape(domain: Domain, kind: str, block: int) -> tuple[int, ...] | None:
    """The block-grid shape (1D to 3D) when the regions are the C-order blocks of a grid, else None."""
    if kind == "blocks" and domain.kind in ("grid", "latlon") and 1 <= len(domain.shape) <= 3:
        return tuple(-(-int(s) // int(block)) for s in domain.shape)
    return None


def _anchor_symbols(a: np.ndarray, nb: tuple[int, ...] | None) -> np.ndarray:
    """Anchor codes minus their prediction: the Lorenzo predictor of the block grid with zeros outside it (the
    difference along every axis), or the difference along the region order."""
    if nb is None:
        return np.diff(a, prepend=0)
    g = a.reshape(nb)
    for axis in range(g.ndim):
        g = np.diff(g, axis=axis, prepend=0)
    return g.reshape(-1)


def _anchor_codes(sym: np.ndarray, nb: tuple[int, ...] | None) -> np.ndarray:
    """Inverse of :func:`_anchor_symbols`."""
    if nb is None:
        return np.cumsum(sym, dtype=np.int64)
    g = sym.reshape(nb)
    for axis in range(g.ndim):
        g = np.cumsum(g, axis=axis, dtype=np.int64)
    return g.reshape(-1)


def _anchor_field(a: np.ndarray, labels: np.ndarray, step: float) -> np.ndarray:
    """The piecewise-constant anchor ``m_i = a_{label(i)} * step`` in float64."""
    return a[labels].astype(np.float64) * step


def _weights_kind(domain: Domain) -> str:
    return _WEIGHTS_KIND[domain.kind]


def _labels_sha256(labels) -> str:
    return hashlib.sha256(np.asarray(labels, dtype="<i8").tobytes()).hexdigest()


def _offset_specs(base: Codec, x, domain: Domain, eps_q: float, w, labels, n_regions: int, k: int,
                  tau_p: float | None, choice: str):
    """The base description of ``x`` at ``eps_q`` and our streams from it: the base's streams with the residual re-coded
    on the offsets and no escapes, under ``base.``, then ``offsets`` (none for a single offset)."""
    base_desc = base.encode(x, domain, eps_q)
    p, _ = base.residual_parts(base_desc, domain)
    r = x.reshape(-1).astype(np.float64) - p
    step = 2.0 * eps_q
    written: dict[bytes, StreamSpec] = {}  # the residual streams the choice measured, so the winner is coded once

    def size(codes):
        spec = written[codes.tobytes()] = base.residual_stream(codes, domain)
        return len(spec.data)

    coded = size if base.residual_mode == "adaptive" else None  # a plain base writes one static table
    layout = base.residual_layout(domain)
    j = choose(r, w, labels, n_regions, step, k, tau_p, layout=layout, choice=choice, coded=coded)
    q = np.rint((r - offset_of(step, k, j)[labels]) / step).astype(np.int64)
    data = dict(base_desc.streams)
    specs = []
    for e in base_desc.header["streams"]:
        if e["name"] == "residual":
            spec = written.get(q.tobytes()) or base.residual_stream(q, domain)
        elif e["name"] == "escapes":
            spec = StreamSpec("escapes", "escapes", "raw", 0, EscapeCoder.encode([], []))
        else:
            spec = StreamSpec(e["name"], e["role"], e["coder"], e["count"], data[e["name"]])
        specs.append(StreamSpec("base." + spec.name, spec.role, spec.coder, spec.count, spec.data))
    if k > 1:
        specs.append(offsets_stream(j, k))
    return base_desc, specs


def _offset_values(
    base: Codec, base_desc: Description, description: Description, domain: Domain, labels, n_regions: int, eps_q: float,
    k: int, perturb=None, device=None,
) -> dict[str, Any]:
    """``v = p + (s q + o)`` in float64 of an offset description, with torch on ``device`` when one is given."""
    data = dict(description.streams)
    if data.get("base.escapes") != b"":
        raise DescriptionError("the base.escapes stream must be present and empty")
    if k > OFFSET_LIMIT:
        raise DescriptionError(f"offset_count {k} is above the limit of {OFFSET_LIMIT}")
    if k == 1 and "offsets" in data:
        raise DescriptionError("an offsets stream is present although offset_count is 1")
    p, q = base.residual_parts(base_desc, domain)
    if k > 1:
        entry = next((e for e in description.header["streams"] if e["name"] == "offsets"), None)
        if entry is None or "offsets" not in data:
            raise DescriptionError("the offsets stream is missing")
        j = read_offsets(data["offsets"], entry["coder"], n_regions, k)
    else:
        j = np.zeros(n_regions, dtype=np.int64)
    step = 2.0 * eps_q
    o = offset_of(step, k, j)[labels]
    if perturb is not None:
        p = np.asarray(perturb("p", p.copy()), dtype=np.float64)
    if device is None:
        v = p + (step * q + o)
    else:
        import torch

        pt, qt, ot = (torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (p, q, o))
        v = (pt + (qt.double() * step + ot)).cpu().numpy()
    return {"v": v, "prediction": p, "codes": q, "offsets": j, "offset_count": k, "step": step}


@contextmanager
def recording_base(base: Codec, params: dict[str, Any]):
    """While a wrapper encodes with ``base``: a base whose encoder may keep a fixed tree (the tree guard of the
    tessellation) writes that tree into ``params["base_params"]``, and the wrapper's decoder reads its streams with it.
    """
    guarded = hasattr(base, "_wrapper_params")
    if guarded:
        base._wrapper_params = params
    try:
        yield
    finally:
        if guarded:
            base._wrapper_params = None


class _Wrapper(Codec):
    """Shared by the codecs that wrap a registered base codec: parameters, regions, base streams and the header."""

    supports_conservation = True
    _base_instance: Codec | None = None  # a trained base the caller supplied (see ``with_base``)

    @classmethod
    def with_base(cls, base: Codec, **params: Any):
        """A codec over an existing base instance, for a base that carries trained state (a learned codec): the
        description records the base's parameters, state hash included, and decoding checks them against this base."""
        params.pop("base", None)
        params.pop("base_params", None)
        codec = cls(base=base.id, base_params=base.params, **params)
        codec._base_instance = base
        return codec

    def _base_codec(self, params: dict[str, Any]) -> Codec:
        inst = self._base_instance
        if inst is not None and inst.id == params["base"]:
            return inst
        return _make_base(params["base"], params["base_params"])

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        base = _take(params, "base", "lorenzo")
        base_params = _take(params, "base_params", {})
        regions = _take(params, "regions", "blocks")
        block = _take(params, "block", 16)
        delta = _take(params, "delta", None)
        sha = _take(params, "labels_sha256", None)
        out = cls._validate_own(params)  # pops the class's own keys; what remains is unknown
        if params:
            raise ValueError(f"unknown {cls.id} parameters {sorted(params)}")
        if not isinstance(base, str) or not isinstance(base_params, dict):
            raise ValueError("base must be a codec id and base_params a dict")
        inst = _make_base(base, base_params)  # KeyError listing the available ids; ValueError on bad base parameters
        if regions not in ("blocks", "leaves", "given"):
            raise ValueError(f"regions must be 'blocks', 'leaves' or 'given', got {regions!r}")
        out.update(
            base=base,
            base_params=_with_state(inst.params, base_params),
            regions=regions,
            block=_int(block, "block", 1),
            delta=None if delta is None else _num(delta, "delta", lo=0.0),
        )
        if sha is not None:
            out["labels_sha256"] = str(sha)
        cls._finish_params(out, inst)
        return out

    @classmethod
    def _validate_own(cls, params: dict[str, Any]) -> dict[str, Any]:
        return {}

    @classmethod
    def _finish_params(cls, out: dict[str, Any], base_inst: Codec) -> None:
        return None

    def _check_base_device(self, description: Description, base_device) -> None:
        """Refuse a ``base_device`` a learned base cannot decode this description on, before anything is decoded: a
        description of another codec or of a base without a network is left to the decode."""
        if str(base_device) == "cpu" or description.header["codec"]["id"] != self.id:
            return
        params = read_params(self.id, description.header["codec"]["params"])
        check = getattr(_REGISTRY.get(params.get("base")), "_check_device", None)
        if check is not None:
            check(base_device, params["base_params"])

    # helpers --------------------------------------------------------------------------------------------------
    @staticmethod
    def _effective_regions(domain: Domain, regions: str) -> str:
        if regions == "given":
            return "given"
        return "blocks" if domain.kind in ("grid", "latlon") else "leaves"

    def _check_header(self, description: Description, domain: Domain):
        description.check_seal()
        h = description.header
        if h["codec"]["id"] != self.id:
            raise DescriptionError(f"codec mismatch: description is {h['codec']['id']!r}, this codec is {self.id!r}")
        if h["domain"]["sha256"] != domain.sha256():
            raise DescriptionError("domain mismatch: the description was written on a different domain (hash differs)")
        return h

    @staticmethod
    def _split_base(description: Description, domain: Domain, params, eps_base: float, prefixes=()):
        """Rebuild the base codec's description from the ``base.*`` streams of ours.

        Under ``anchor="means"`` or ``offsets`` above 1 the base coded the shifted residual: its header dtype and value
        range are the ``anchor_base`` record of the codec params, not the outer header's."""
        h = description.header
        data = dict(description.streams)
        specs = [
            StreamSpec(e["name"][5:], e["role"], e["coder"], e["count"], data[e["name"]])
            for e in h["streams"]
            if e["name"].startswith("base.")
        ]
        if not specs:
            raise DescriptionError("the description holds no base streams")
        shifted = params.get("mechanism") != "offset" and (
            params.get("anchor") == "means" or int(params.get("offsets", 1)) > 1
        )
        ab = params.get("anchor_base") if shifted else None
        if shifted and ab is None:
            raise DescriptionError("the description does not record the shifted base's header (anchor_base)")
        value = ab if ab is not None else h["value"]
        header = make_header(
            codec_id=params["base"],
            params=params["base_params"],
            domain=domain,
            dtype=value["dtype"],
            value_min=value["min"],
            value_max=value["max"],
            eps=eps_base,
            streams=specs,
            prefixes=prefixes,
        )
        return Description(header, [(s.name, s.data) for s in specs])

    @staticmethod
    def _join_base(base_desc: Description) -> list[StreamSpec]:
        data = dict(base_desc.streams)
        return [
            StreamSpec("base." + e["name"], e["role"], e["coder"], e["count"], data[e["name"]])
            for e in base_desc.header["streams"]
        ]

    def _given_labels(self, params, labels):
        if params["regions"] != "given":
            return None
        if labels is None:
            raise ValueError("the description uses given regions: pass the labels to decode")
        if params.get("labels_sha256") and _labels_sha256(labels) != params["labels_sha256"]:
            raise ValueError("the labels differ from those the description was written with (hash differs)")
        return labels

    def _eps_rel(self, eps, eps_rel, value_range):
        if eps_rel is None and value_range is not None:
            span = float(value_range[1]) - float(value_range[0])
            if span > 0:
                return eps / span
        return eps_rel

    def _unused(self, *a, **k):
        raise NotImplementedError(f"codec {self.id!r} encodes and decodes whole descriptions only")

    _encode = _unused
    _decode = _unused


class _Conserving(_Wrapper):
    """Base wrapper that transmits the quantized region functionals (``certified`` and ``lsq-projection``)."""

    _boxed = False
    _refines = False
    _anchors = False  # True where the codec carries the ``anchor`` parameter
    _offsetted = False  # True where the codec carries the ``offsets`` parameter

    @classmethod
    def _validate_own(cls, params):
        k_func = _take(params, "functionals", 1)
        mode = _asked(_take(params, "target_prediction", None))
        out = {"functionals": k_func}
        if k_func not in (1, 3) or isinstance(k_func, bool):
            raise ValueError(f"functionals must be 1 or 3, got {k_func!r}")
        if mode not in (None, "base", "neighbors"):
            raise ValueError(f"target_prediction must be 'base' or 'neighbors', got {mode!r}")
        out["target_prediction"] = mode
        out.update(cls._validate_conserving(params))
        return out

    @classmethod
    def _validate_conserving(cls, params):
        return {}

    @classmethod
    def _finish_params(cls, out, base_inst):
        if out["target_prediction"] is None:
            exact = getattr(type(base_inst), "bit_exact_decode", False)
            out["target_prediction"] = _Resolved("base" if exact else "neighbors")

    # stage hooks ----------------------------------------------------------------------------------------------
    def _plan(self, params, domain, dtype, vmin, vmax, eps, tau, labels, kind):
        beta = 0.0 if params.get("mechanism") == "offset" else params.get("beta", 0.0)
        return _Plan(params, domain, dtype, vmin, vmax, eps, tau, labels, kind, beta=beta, boxed=self._boxed)

    def encode(
        self, values, domain: Domain, eps: float, *, tau: float | None = None, delta: float | None = None,
        eps_rel: float | None = None, value_range: tuple[float, float] | None = None, labels=None,
    ) -> Description:
        if tau is None:
            raise ValueError(f"codec {self.id!r} needs tau, the tolerance on every region integral")
        tau = _num(tau, "tau", lo=0.0, strict_lo=True)
        x = check_input(values, domain, eps)
        eps = float(eps)
        vmin, vmax = float(x.min()), float(x.max())
        params = dict(self._params)
        span = (float(value_range[1]) - float(value_range[0])) if value_range is not None else vmax - vmin
        if delta is None:
            delta = params["delta"] if params["delta"] is not None else _default_delta(eps, span)
        params["delta"] = _num(delta, "delta", lo=0.0)
        kind = self._effective_regions(domain, params["regions"])
        params["regions"] = kind
        if kind == "given":
            if labels is None:
                raise ValueError("regions 'given' needs labels")
            params["labels_sha256"] = _labels_sha256(labels)
        direct = self._direct(x, domain, eps, tau, params, vmin, vmax, eps_rel, value_range, labels, kind)
        if direct is not None:
            return direct
        betas = AUTO_BETAS if params.get("beta") == "auto" else [params.get("beta")]
        auto_anchor = params.get("anchor") == "auto"
        anchors = ("none", "means") if auto_anchor else [params.get("anchor")]
        auto_offsets = params.get("offsets") == "auto"
        if auto_offsets:
            offsets = AUTO_OFFSETS if self._base_codec(params).value_grid else (1,)
        else:
            offsets = [params.get("offsets")]
        best = None
        for beta in betas:  # "auto": the encoder keeps the trial with the fewest payload bits; a tie keeps the first
            for anchor in anchors:
                for k in offsets:  # K = 1 first, so a tie keeps the description the release before offsets wrote
                    trial = dict(params)
                    if beta is not None:
                        trial["beta"] = beta
                    if anchor is not None:
                        trial["anchor"] = anchor
                    if k is not None:
                        trial["offsets"] = k
                    try:
                        desc = self._encode_one(
                            x, domain, eps, tau, trial, vmin, vmax, eps_rel, value_range, labels, kind
                        )
                    except _OffsetsRefused:
                        if not auto_offsets:
                            raise
                        continue
                    except _AnchorRefused:
                        if not auto_anchor:
                            raise
                        continue
                    if best is None or desc.payload_bits < best.payload_bits:
                        best = desc
        return best

    def _encode_one(self, x, domain, eps, tau, params, vmin, vmax, eps_rel, value_range, labels, kind):
        plan = self._plan(params, domain, x.dtype, vmin, vmax, eps, tau, labels, kind)
        xf = x.reshape(-1).astype(np.float64)
        base = self._base_codec(params)
        anchor_specs: list[StreamSpec] = []
        offset_specs: list[StreamSpec] = []
        edtype = x.dtype
        m = off = None  # the anchor field and the offset field, when the description has them
        if params.get("anchor") == "means":
            m, anchor_specs = self._anchor(plan, params, xf, domain)
        k_off = int(params.get("offsets", 1))
        if k_off > 1:
            off, offset_specs = self._offsets(plan, xf if m is None else xf - m, k_off)
        if m is not None or off is not None:
            shifted = xf if m is None else xf - m
            if off is not None:
                shifted = shifted - off
            try:
                with recording_base(base, params):
                    base_desc = base.encode(shifted.reshape(x.shape), domain, plan.eps_q)
            except ValueError as exc:
                refused = _AnchorRefused if m is not None else _OffsetsRefused
                raise refused(f"the base codec {params['base']!r} refuses float64 input: {exc}") from exc
            hv = base_desc.header["value"]
            params["anchor_base"] = {"dtype": hv["dtype"], "min": hv["min"], "max": hv["max"]}
            edtype = np.dtype(hv["dtype"])
            v0b = _add_back(base.decode(base_desc, domain).reshape(-1).astype(np.float64), m, off)
        else:
            with recording_base(base, params):
                base_desc = base.encode(x, domain, plan.eps_q)
            v0b = base.decode(base_desc, domain).reshape(-1).astype(np.float64)
        esc, _ = EscapeCoder.decode(base_desc.stream("escapes"), edtype)
        box = np.full(xf.size, plan.b, dtype=np.float64)
        box[esc] = 0.0
        q = _check_codes(plan.moments(xf), plan.steps)
        mhat = q * plan.steps
        mode = params["target_prediction"]
        pred = _check_codes(plan.moments(v0b), plan.steps) if mode == "base" else None
        specs = anchor_specs + offset_specs + self._join_base(base_desc) + [_pack_targets(q, pred, mode)]
        if self._refines:
            v0, box, refine_specs, n_exact = self._refine(plan, xf, v0b, box, mhat)
            specs += refine_specs
            params["exact_regions"] = n_exact
        desc = make_description(
            codec_id=self.id,
            params=header_params(params),
            domain=domain,
            dtype=x.dtype.name,
            value_min=vmin,
            value_max=vmax,
            eps=eps,
            eps_rel=self._eps_rel(eps, eps_rel, value_range),
            conservation={"tau": tau, "regions": kind, "n_regions": plan.n_regions, "weights": _weights_kind(domain)},
            streams=specs,
            prefixes=_wrapper_prefixes(base_desc.header["prefixes"], anchor_specs + offset_specs),
        )
        self._verify(desc, domain, x, plan, labels)
        return desc

    def _direct(self, x, domain, eps, tau, params, vmin, vmax, eps_rel, value_range, labels, kind):
        """A description that needs no trials over the projection's parameters, or None."""
        return None

    def _header_params(self, raw):
        """The header's codec parameters, completed for descriptions written before a parameter existed."""
        if self._anchors:
            raw.setdefault("anchor", "none")  # descriptions written before the anchor existed
        if self._offsetted:
            raw.setdefault("offsets", 1)  # descriptions written before the offsets existed
        return raw

    def _refine(self, plan, xf, v0b, box, mhat):
        raise NotImplementedError

    @staticmethod
    def _anchor(plan, params, xf, domain):
        """(anchor field, [anchor stream]) of the encoder: the region means at step ``2 b``, coded with prediction."""
        step = 2.0 * plan.b
        mu = np.bincount(plan.labels, weights=plan.w * xf, minlength=plan.n_regions) / plan.wk
        scaled = np.abs(mu / step)
        if scaled.size and not float(scaled.max()) <= 2.0**52:
            raise _AnchorRefused("the region means are too large for the anchor step to be coded in float64")
        a = np.rint(mu / step).astype(np.int64)
        nb = _anchor_shape(domain, plan.kind, params["block"])
        spec = StreamSpec("anchor", "side", "ans-static", int(a.size), encode_ints(_anchor_symbols(a, nb)))
        return _anchor_field(a, plan.labels, step), [spec]

    @staticmethod
    def _offsets(plan, x1, k):
        """(offset field, [offsets stream]) of the encoder: the grid offset of every region chosen on ``x1``, the field
        after the anchor, with the base's grid spacing ``2 eps_q``; the stream holds the K-ary index of every region."""
        step = 2.0 * plan.eps_q
        j = _choose_offsets(x1, plan.w, plan.labels, plan.n_regions, step, k)
        spec = StreamSpec("offsets", "side", "ans-static", int(j.size), encode_ints(j))
        return _offset_field(j, plan.labels, step, k), [spec]

    def _verify(self, desc, domain, x, plan, labels):
        y = self.decode(desc, domain, labels=labels).reshape(-1).astype(np.float64)
        xf = x.reshape(-1).astype(np.float64)
        err = np.abs(y - xf)
        if self._boxed:
            bad = np.flatnonzero(~(err <= plan.eps))
            if bad.size:
                i = int(bad[0])
                raise RuntimeError(
                    f"pointwise bound violated at value {i} (region {int(plan.labels[i])}): "
                    f"error {err[i]:.6g} > eps {plan.eps:.6g}"
                )
        self._check_integrals(plan, xf, y)

    @staticmethod
    def _check_integrals(plan, xf, y):
        d = plan.moments(y - xf)
        lim = plan.tau * (np.stack([np.ones(plan.n_regions)] + [plan.rad] * (plan.k_func - 1), axis=1))
        bad = np.argwhere(~(np.abs(d) <= lim))
        if bad.size:
            k, j = int(bad[0][0]), int(bad[0][1])
            raise RuntimeError(
                f"region {k}: functional {j} is off by {abs(d[k, j]):.6g}, above its tolerance {lim[k, j]:.6g}"
            )

    # decode ---------------------------------------------------------------------------------------------------
    def _prepare(self, description: Description, domain: Domain, labels):
        """(header, validated parameters, plan, dtype) of a description, or DescriptionError."""
        h = self._check_header(description, domain)
        try:
            params = type(self)._validate_params(self._header_params(read_params(self.id, h["codec"]["params"])))
        except DescriptionError:
            raise
        except (KeyError, ValueError) as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
        given = self._given_labels(params, labels)
        try:
            if h["conservation"] is None:
                raise DescriptionError("the description carries no conservation record")
            if params["delta"] is None:
                raise DescriptionError("the description does not record the decoder tolerance delta")
            offset = params.get("mechanism") == "offset"
            if offset and params.get("offset_count") is None:
                raise DescriptionError("the description does not record offset_count")
            if not offset and params.get("beta") == "auto":
                raise DescriptionError("the description does not record the box share beta the encoder chose")
            if not offset and params.get("anchor") == "auto":
                raise DescriptionError("the description does not record the anchor the encoder chose")
            if not offset and params.get("offsets") == "auto":
                raise DescriptionError("the description does not record the offsets the encoder chose")
            dtype = np.dtype(h["value"]["dtype"])
            eps = float(h["bound"]["eps"])
            tau = float(h["conservation"]["tau"])
            plan = self._plan(params, domain, dtype, h["value"]["min"], h["value"]["max"], eps, tau, given,
                              params["regions"])
            if plan.n_regions != h["conservation"]["n_regions"]:
                raise DescriptionError("the regions rebuilt from the domain differ in number from the description's")
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return h, params, plan, dtype

    def _reconstruct(self, description: Description, domain: Domain, labels, perturb, platform=None,
                     base_device: str = "cpu"):
        self._check_base_device(description, base_device)
        h, params, plan, dtype = self._prepare(description, domain, labels)
        try:
            data = dict(description.streams)
            base = self._base_codec(params)
            base_desc = self._split_base(description, domain, params, plan.eps_q)
            v0b = base.decode(base_desc, domain, **base._device_kwargs(base_device)).reshape(-1).astype(np.float64)
            edtype = dtype
            m = off = None
            if params.get("anchor") == "means":
                if "anchor" not in data:
                    raise DescriptionError("the anchor stream is missing")
                nb = _anchor_shape(domain, plan.kind, params["block"])
                a = _anchor_codes(decode_ints(data["anchor"], plan.n_regions), nb)
                m = _anchor_field(a, plan.labels, 2.0 * plan.b)
            k_off = int(params.get("offsets", 1))
            if k_off > 1:
                off = self._decode_offsets(plan, data, k_off)
            if m is not None or off is not None:
                v0b = _add_back(v0b, m, off)
                edtype = np.dtype(params["anchor_base"]["dtype"])
            if "base.escapes" not in data:
                raise DescriptionError("the base.escapes stream is missing")
            esc, _ = EscapeCoder.decode(data["base.escapes"], edtype)
            if esc.size and esc.max() >= v0b.size:
                raise DescriptionError("an escape index lies outside the domain")
            box = np.full(v0b.size, plan.b, dtype=np.float64)
            box[esc] = 0.0
            mode = params["target_prediction"]
            pred = _check_codes(plan.moments(v0b), plan.steps) if mode == "base" else None
            if "targets" not in data:
                raise DescriptionError("the targets stream is missing")
            q = _unpack_targets(data["targets"], plan.n_regions, plan.k_func, pred, mode)
            mhat = q * plan.steps
            v0 = v0b
            if self._refines:
                v0, box = self._apply_refinement(plan, data, {e["name"]: e["count"] for e in h["streams"]}, v0b, box)
            v0_in = v0 if perturb is None else np.asarray(perturb("v0", v0.copy()), dtype=np.float64)
            if platform is None:
                v, lam, iters = self._solve(plan, v0_in, box, mhat, perturb)
            else:
                v, lam, iters = self._solve(plan, v0_in, box, mhat, perturb, platform)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return {"plan": plan, "v0": v0, "box": box, "targets": mhat, "v": v, "lam": lam, "iterations": iters}

    @staticmethod
    def _decode_offsets(plan, data, k):
        """The offset field of the ``offsets`` stream, or DescriptionError."""
        if "offsets" not in data:
            raise DescriptionError("the offsets stream is missing")
        j = decode_ints(data["offsets"], plan.n_regions)
        if j.size and (j.min() < 0 or j.max() >= k):
            raise DescriptionError(f"an offsets symbol lies outside 0..{k - 1}")
        return _offset_field(j, plan.labels, 2.0 * plan.eps_q, k)

    def _apply_refinement(self, plan, data, counts, v0b, box):
        return v0b, box

    def _solve(self, plan, v0, box, mhat, perturb):
        raise NotImplementedError

    def decode(
        self, description: Description, domain: Domain, *, labels=None, base_device: str = "cpu", _perturb=None,
    ) -> np.ndarray:
        """Decode; ``base_device`` is where the network of a learned base runs (``LearnedCodec.decode``)."""
        st = self._reconstruct(description, domain, labels, _perturb, base_device=base_device)
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return st["v"].astype(st["plan"].dtype).reshape(want)


@register
class CertifiedCodec(_Conserving):
    """``certified``: any base codec, plus a decoder-platform-independent pointwise bound and region integrals (for a
    learned base, in double precision).

    Parameters: ``base`` (default ``lorenzo``) and ``base_params``; ``beta`` (default ``"auto"``: the encoder tries
    0.02, 0.035, 0.05, 0.08, 0.12 and 0.16 and keeps the smallest description; a number fixes it) the share of eps left
    to the projection; ``anchor`` (default ``"auto"``): ``"none"`` codes the field with the base codec, ``"means"``
    first transmits the region means quantized at step ``2 beta eps`` and has the base code the field minus that
    piecewise-constant anchor (in float64; the codec params then record ``anchor_base``, the base header's dtype and
    value range), ``"auto"`` tries both for every beta and keeps the fewest payload bits, a tie keeping ``"none"``;
    the decoder refuses ``"auto"`` and reads a description without ``anchor`` as ``"none"``; ``offsets`` (default
    ``"auto"``; 1, 2, 4, 8, 16 or 32): the number of grid offsets a region chooses among when the base codec quantizes
    on a value grid (``Codec.value_grid``), 1 being none; ``"auto"`` tries 1 and 16 on such a base (inside every beta
    and anchor trial, 1 first so a tie keeps the description of the release before the offsets) and 1 on any other, an
    explicit K above 1 on any other base raises ValueError; the decoder refuses ``"auto"`` and reads a description
    without ``offsets`` as 1; ``regions`` (``blocks``,
    ``leaves`` or ``given``) and ``block`` (16); ``functionals`` (1 or 3); ``target_prediction`` (``base`` when the
    base codec class has ``bit_exact_decode = True``, else ``neighbors``);
    ``delta`` the decoder tolerance (default ``min(1e-6 * value_range, 1e-3 * eps)``); ``mechanism`` (``"auto"``
    default, ``"offset"``, ``"projection"``; see the module docstring): ``"auto"`` takes the projection for three
    functionals, for a base without a residual grid, above 4096 offsets and when any of ``beta``, ``anchor`` or
    ``offsets`` is given, the offsets otherwise; the header records the mechanism taken and a header without it is a
    projection; ``offset_count`` (None: ``floor(eps_q W_max / tau') + 1``; a smaller count that leaves a region without
    a conserving offset raises ValueError) and ``offset_choice`` (``"rate"``, the conserving offset that codes
    cheapest, or ``"smallest-error"``). ``beta``, ``anchor``, ``offsets`` and ``target_prediction`` belong to the
    projection. Under the offsets the streams are ``base.<name>`` (the base's at ``eps_q``, the residual re-coded and
    the escapes empty) and, unless K is 1, ``offsets``.
    ``encode(values, domain, eps, *, tau, delta=None, eps_rel=None, value_range=None, labels=None)`` needs ``tau``;
    ``decode(description, domain, *, labels=None)`` needs the labels for ``given`` regions.

    The description's streams, in order, are ``anchor`` (only with ``anchor="means"``: the anchor codes minus the
    Lorenzo prediction over the block grid, or minus the previous region when the regions are not grid blocks),
    ``offsets`` (only with ``offsets`` above 1: the index of every region's grid offset, ``ans-static``),
    ``base.<name>`` (every stream of the base description), ``targets`` (the quantized functionals, coded against the
    base reconstruction or as differences along the regions), ``refine`` (one level per region, 0..3 refinement and 4
    for a region stored exactly), ``refine.positions`` (the gaps between the refined values of a region) and
    ``refine.residual`` (the refined residual codes followed by the exact values).
    """

    id = "certified"
    _boxed = True
    _refines = True
    _anchors = True
    _offsetted = True

    @classmethod
    def _validate_conserving(cls, params):
        beta = _take(params, "beta", "auto")
        offsets = _take(params, "offsets", "auto")
        if offsets != "auto" and (isinstance(offsets, bool) or not isinstance(offsets, (int, np.integer))
                                  or offsets not in OFFSET_COUNTS):
            raise ValueError(f"offsets must be 'auto' or one of {OFFSET_COUNTS}, got {offsets!r}")
        mechanism = _take(params, "mechanism", "auto")
        count = _take(params, "offset_count", None)
        choice = _asked(_take(params, "offset_choice", None))
        if mechanism not in MECHANISMS:
            raise ValueError(f"mechanism must be one of {MECHANISMS}, got {mechanism!r}")
        if choice not in (None, "rate", "smallest-error"):
            raise ValueError(f"offset_choice must be 'rate' or 'smallest-error', got {choice!r}")
        if count is not None:
            count = _int(count, "offset_count", 1)
        exact = _take(params, "exact_regions", None)
        anchor = _take(params, "anchor", "auto")
        anchor_base = _take(params, "anchor_base", None)
        if anchor not in ("none", "means", "auto"):
            raise ValueError(f"anchor must be 'none', 'means' or 'auto', got {anchor!r}")
        if beta == "auto":
            out = {"beta": "auto"}
        else:
            out = {"beta": _num(beta, "beta", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)}
        if exact is not None:
            out["exact_regions"] = _int(exact, "exact_regions", 0)
        out["mechanism"], out["offset_count"], out["offset_choice"] = mechanism, count, choice
        out["anchor"] = anchor
        out["offsets"] = offsets if offsets == "auto" else int(offsets)
        if anchor_base is not None:
            ok = isinstance(anchor_base, dict) and set(anchor_base) == {"dtype", "min", "max"}
            if not ok or not isinstance(anchor_base["dtype"], str):
                raise ValueError("anchor_base must be {'dtype', 'min', 'max'}")
            out["anchor_base"] = {
                "dtype": anchor_base["dtype"],
                "min": _num(anchor_base["min"], "anchor_base min"),
                "max": _num(anchor_base["max"], "anchor_base max"),
            }
        return out

    def __init__(self, **params: Any) -> None:
        names = ("offset_count", "offset_choice", "target_prediction")
        given = frozenset(n for n in names if _asked(params.get(n)) is not None)
        super().__init__(**params)
        self._given = given  # ``params`` holds the resolved values; which were asked for decides the mechanism

    @classmethod
    def _finish_params(cls, out, base_inst):
        named = [n for n in ("offset_count", "offset_choice") if out[n] is not None]
        out["offset_choice"] = out["offset_choice"] or _Resolved("rate")
        if out["mechanism"] == "offset" or named:
            why = []
            if out["mechanism"] == "projection":
                why.append("mechanism='projection' was asked for")
            if out["functionals"] != 1:
                why.append("they hold one functional per region, not functionals=3")
            if not base_inst.residual_grid:
                why.append(f"the base {out['base']!r} has no residual grid")
            given = [n for n in ("beta", "anchor", "offsets") if out[n] != "auto"]
            given += [n for n in ("target_prediction", "exact_regions", "anchor_base") if out.get(n) is not None]
            if given:
                why.append(f"they take no parameter of the projection: {', '.join(given)}")
            if why:
                asked = ", ".join(named) if named else "mechanism='offset'"
                raise ValueError(f"{asked} cannot run: the offsets are not available here: " + "; ".join(why))
            if out["mechanism"] == "offset":
                return  # target_prediction belongs to the projection
        super()._finish_params(out, base_inst)
        if out["offsets"] not in ("auto", 1) and not base_inst.value_grid:
            raise ValueError(
                f"offsets={out['offsets']} needs a base codec that quantizes on a value grid; {out['base']!r} does not "
                "(offsets='auto' then uses none)"
            )

    # the offset mechanism ---------------------------------------------------------------------------------------
    def _direct(self, x, domain, eps, tau, params, vmin, vmax, eps_rel, value_range, labels, kind):
        """Resolve ``mechanism`` and, for the offsets, write the description; for the projection the parameters of
        the offsets are dropped from the header and None goes back to the trials."""
        if params["mechanism"] == "auto":
            params["mechanism"] = "projection"
            if self._given & {"offset_count", "offset_choice"}:  # checked at construction: the offsets can run
                params["mechanism"] = "offset"
            elif (
                params["functionals"] == 1 and all(params[n] == "auto" for n in ("beta", "anchor", "offsets"))
                and "target_prediction" not in self._given and self._base_codec(params).residual_grid
            ):
                plan = _Plan(params, domain, x.dtype, vmin, vmax, eps, tau, labels, kind, beta=0.0)
                if (params["offset_count"] or offset_count(plan.eps_q, plan.w_max, plan.tau_p)) <= MAX_OFFSETS:
                    params["mechanism"] = "offset"
        if params["mechanism"] != "offset":
            del params["offset_count"], params["offset_choice"]
            return None
        for name in ("beta", "anchor", "offsets", "target_prediction", "exact_regions", "anchor_base"):
            params.pop(name, None)
        return self._encode_one(x, domain, eps, tau, params, vmin, vmax, eps_rel, value_range, labels, kind)

    def _header_params(self, raw):
        mechanism = raw.get("mechanism", "projection")  # descriptions written before the offsets mechanism
        if mechanism == "auto":
            raise DescriptionError("the description does not record the mechanism the encoder chose")
        if mechanism == "offset":
            return raw
        raw["mechanism"] = mechanism
        return super()._header_params(raw)

    def _encode_one(self, x, domain, eps, tau, params, vmin, vmax, eps_rel, value_range, labels, kind):
        if params.get("mechanism") != "offset":
            return super()._encode_one(x, domain, eps, tau, params, vmin, vmax, eps_rel, value_range, labels, kind)
        plan = self._plan(params, domain, x.dtype, vmin, vmax, eps, tau, labels, kind)
        k = params["offset_count"] or offset_count(plan.eps_q, plan.w_max, plan.tau_p)
        if k > OFFSET_LIMIT:
            raise _over_limit(k, plan.eps_q, plan.w_max, plan.tau_p, (plan.delta + plan.slack_int) * plan.w_max,
                              params["offset_count"], "; mechanism='projection' serves any tau")
        base = self._base_codec(params)
        with recording_base(base, params):
            base_desc, specs = _offset_specs(
                base, x, domain, plan.eps_q, plan.w, plan.labels, plan.n_regions, k, plan.tau_p, params["offset_choice"]
            )
        params["offset_count"] = k
        desc = make_description(
            codec_id=self.id,
            params=header_params(params),
            domain=domain,
            dtype=x.dtype.name,
            value_min=vmin,
            value_max=vmax,
            eps=eps,
            eps_rel=self._eps_rel(eps, eps_rel, value_range),
            conservation={"tau": tau, "regions": kind, "n_regions": plan.n_regions, "weights": _weights_kind(domain)},
            streams=specs,
            prefixes=base_desc.header["prefixes"],
        )
        self._verify(desc, domain, x, plan, labels)
        return desc

    def _reconstruct(self, description: Description, domain: Domain, labels, perturb, platform=None, device=None,
                     base_device: str = "cpu"):
        self._check_base_device(description, base_device)
        h, params, plan, _ = self._prepare(description, domain, labels)
        if params.get("mechanism") != "offset":
            return super()._reconstruct(description, domain, labels, perturb, platform, base_device)
        try:
            base = self._base_codec(params)
            base_desc = self._split_base(description, domain, params, plan.eps_q)
            with base._on_device(base_device):
                st = _offset_values(base, base_desc, description, domain, plan.labels, plan.n_regions, plan.eps_q,
                                    params["offset_count"], perturb, device)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return {**st, "plan": plan}

    # encoder side: refinement -----------------------------------------------------------------------------------
    def _accepted(self, plan, v0, box, mhat, mom_true):
        ok = feasible(v0, plan.w, plan.labels, plan.n_regions, mhat, box, plan.delta, plan.k_func, plan.coords)
        g0 = plan.moments(v0)
        if plan.k_func == 1:  # the projection moves the integral from sum w v0 toward m_hat, never past it
            ok |= np.abs(g0[:, 0] - mom_true[:, 0]) <= plan.tol[:, 0]
        else:
            frozen = np.bincount(plan.labels, weights=(box > 0).astype(np.float64), minlength=plan.n_regions) == 0
            ok |= frozen & (np.abs(g0 - mom_true) <= plan.tol).all(axis=1)
        return ok

    def _mark_region(self, plan, k, xf, v0b, box, mhat, mom_true):
        """Value-level refinement of one infeasible region (K = 1): (ranks, level, codes) or None for exact storage.

        Refines the values whose base error ``e = u - v0`` has the sign of the residual ``r``, largest ``w |e|`` first,
        the fewest that make the region feasible (with the delta margin) or bring its integral within tau'; each at
        ``eps_q / 4**level`` keeping its box. Level 1 first; if all same-sign values do not suffice, levels 2 and 3.
        """
        idx = plan.order[plan.starts[k] : plan.starts[k] + plan.counts[k]]
        e, wi, bx = xf[idx] - v0b[idx], plan.w[idx], box[idx]
        s0 = float(np.dot(wi, v0b[idx]))
        r = float(mhat[k, 0]) - s0
        cap = float(np.dot(wi, np.where(bx > 0, np.maximum(bx - plan.delta, 0.0), 0.0)))
        cand = np.flatnonzero((np.sign(e) == np.sign(r)) & (bx > 0) & (e != 0))
        cand = cand[np.lexsort((cand, -wi[cand] * np.abs(e[cand])))]
        for level in range(1, MAX_LEVEL + 1):
            if cand.size == 0:
                break
            step = 2.0 * plan.eps_q / 4.0**level
            codes = np.rint(e[cand] / step).astype(np.int64)
            gain = np.cumsum(wi[cand] * codes * step)
            ok = (np.abs(r - gain) <= cap) | (np.abs(s0 + gain - mom_true[k, 0]) <= plan.tol[k, 0])
            hit = np.flatnonzero(ok)
            if hit.size:
                keep = np.sort(cand[: hit[0] + 1])
                return keep, level, np.rint(e[keep] / step).astype(np.int64)
        return None

    def _refine(self, plan, xf, v0b, box_base, mhat):
        n_regions, lab = plan.n_regions, plan.labels
        mom_true = plan.moments(xf)
        v0, box = v0b.copy(), box_base.copy()
        modes = np.zeros(n_regions, dtype=np.int64)
        marks: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # region -> (ranks, codes), refined values only
        ok = self._accepted(plan, v0, box, mhat, mom_true)
        if plan.k_func == 1:
            for k in np.flatnonzero(~ok):
                res = self._mark_region(plan, int(k), xf, v0b, box_base, mhat, mom_true)
                if res is None:
                    modes[k] = EXACT
                    continue
                ranks, level, codes = res
                modes[k] = level
                marks[int(k)] = (ranks, codes)
        else:  # K = 3: whole regions at rising levels (a sign rule does not exist for three functionals)
            while True:
                bad = np.flatnonzero(~ok & (modes < EXACT))
                if bad.size == 0:
                    break
                modes[bad] += 1  # each pass raises some level: at most EXACT passes
                v0, box = v0b.copy(), box_base.copy()
                lvl = modes[lab]
                for level in range(1, MAX_LEVEL + 1):
                    sel = lvl == level
                    if sel.any():
                        step = 2.0 * plan.eps_q / 4.0**level
                        v0[sel] = v0b[sel] + np.rint((xf[sel] - v0b[sel]) / step) * step
                ex = lvl == EXACT
                v0[ex], box[ex] = xf[ex], 0.0
                ok = self._accepted(plan, v0, box, mhat, mom_true)
            for k in np.flatnonzero((modes >= 1) & (modes <= MAX_LEVEL)):
                idx = plan.order[plan.starts[k] : plan.starts[k] + plan.counts[k]]
                step = 2.0 * plan.eps_q / 4.0 ** int(modes[k])
                marks[int(k)] = (np.arange(idx.size), np.rint((xf[idx] - v0b[idx]) / step).astype(np.int64))
        gaps, counts, codes_all = [], [], []
        for k in sorted(marks):
            ranks, codes = marks[k]
            idx = plan.order[plan.starts[k] : plan.starts[k] + plan.counts[k]][ranks]
            if plan.k_func == 1:
                v0[idx] = v0b[idx] + codes * (2.0 * plan.eps_q / 4.0 ** int(modes[k]))
            gaps.append(np.diff(ranks, prepend=-1) - 1)
            counts.append(ranks.size)
            codes_all.append(codes)
        ex = modes[lab] == EXACT
        if plan.k_func == 1:
            v0[ex], box[ex] = xf[ex], 0.0
        codes_cat, gaps_cat = _cat(codes_all), _cat(gaps)
        head = np.concatenate([modes, np.asarray(counts, dtype=np.int64)])
        block = encode_ints(codes_cat)
        out = bytearray()
        put_varint(out, len(block))
        out += block
        ex_idx = np.flatnonzero(ex)
        out += EscapeCoder.encode(ex_idx, xf[ex_idx])
        specs = [
            StreamSpec("refine", "side", "ans-static", n_regions + len(counts), encode_ints(head)),
            StreamSpec("refine.positions", "side", "ans-static", int(gaps_cat.size), encode_ints(gaps_cat)),
            StreamSpec("refine.residual", "residual", "ans-static", int(codes_cat.size + ex_idx.size), bytes(out)),
        ]
        return v0, box, specs, int((modes == EXACT).sum())

    # decoder side -------------------------------------------------------------------------------------------------
    def _apply_refinement(self, plan, data, counts, v0b, box):
        for name in ("refine", "refine.positions", "refine.residual"):
            if name not in data:
                raise DescriptionError(f"the {name} stream is missing")
        n_regions = plan.n_regions
        head = decode_ints(data["refine"], counts["refine"])
        if head.size < n_regions:
            raise DescriptionError("the refine stream is shorter than the number of regions")
        modes, cnt = head[:n_regions], head[n_regions:]
        if modes.min() < 0 or modes.max() > EXACT:
            raise DescriptionError("a refinement mode lies outside 0..4")
        regs = np.flatnonzero((modes >= 1) & (modes <= MAX_LEVEL))
        if cnt.size != regs.size or (cnt.size and (cnt.min() < 1 or (cnt > plan.counts[regs]).any())):
            raise DescriptionError("the refined-value counts do not match the refined regions")
        total = int(cnt.sum())
        gaps = decode_ints(data["refine.positions"], total)
        if total and gaps.min() < 0:
            raise DescriptionError("a refined position gap is negative")
        raw = data["refine.residual"]
        blen, pos = get_varint(raw, 0)
        if pos + blen > len(raw):
            raise DescriptionError("the refine.residual stream is truncated")
        codes = decode_ints(raw[pos : pos + blen], total)
        ex_idx, ex_vals = EscapeCoder.decode(raw[pos + blen :], np.float64)
        if not np.array_equal(ex_idx, np.flatnonzero(modes[plan.labels] == EXACT)):
            raise DescriptionError("the exact values do not match the regions marked exact")
        v0, box = v0b.copy(), box.copy()
        if total:
            owner = np.repeat(regs, cnt)
            run = np.cumsum(gaps + 1)
            first = np.cumsum(cnt) - cnt
            base = np.where(first > 0, run[np.maximum(first - 1, 0)], 0)
            ranks = run - np.repeat(base, cnt) - 1
            if (ranks >= plan.counts[owner]).any():
                raise DescriptionError("a refined position lies outside its region")
            flat = plan.order[plan.starts[owner] + ranks]
            steps = 2.0 * plan.eps_q / 4.0 ** modes[owner].astype(np.float64)
            v0[flat] = v0b[flat] + codes * steps
        v0[ex_idx] = ex_vals
        box[ex_idx] = 0.0
        return v0, box

    def _solve(self, plan, v0, box, mhat, perturb, platform=None):
        if platform is not None:
            return platform(v0, plan.w, plan.labels, plan.n_regions, mhat, box, plan.k_func, plan.coords)
        return project(v0, plan.w, plan.labels, plan.n_regions, mhat, box, plan.k_func, plan.coords, perturb)

    def decode(
        self, description: Description, domain: Domain, *, labels=None, backend: str = "numpy", device: str = "cpu",
        base_device: str = "cpu", _perturb=None,
    ) -> np.ndarray:
        """Decode; ``backend="torch"`` computes the projection with torch in float64 on ``device`` (``"cpu"`` or
        ``"cuda"``) instead of numpy. ``base_device`` is where the network of a learned base runs (in float64, so it
        gives the CPU's values; a description in single precision stays on the CPU). The refinement and the targets
        stay on the CPU, so the
        platforms differ only in the projection of the same ``v0``: the pointwise bound holds on every platform, and
        the region integrals hold within the solver tolerance of the multiplier. A missing torch extra or device is an
        error (``pip install "teselado[learned]"``), never a fall back to numpy."""
        platform = dev = None
        if backend == "torch":
            if _perturb is not None:
                raise ValueError("the decoder perturbation hook is a numpy-backend test hook")
            try:
                from teselado.learned.project import check_device, project_torch
            except ImportError as exc:
                raise ValueError(
                    'backend "torch" needs the learned extra (torch): pip install "teselado[learned]"'
                ) from exc
            dev = check_device(device)

            def platform(*a):
                return project_torch(*a, device=dev)
        elif backend != "numpy":
            raise ValueError(f"unknown decode backend {backend!r}: use 'numpy' or 'torch'")
        st = self._reconstruct(description, domain, labels, _perturb, platform, dev, base_device)
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return st["v"].astype(st["plan"].dtype).reshape(want)

    # prefixes -------------------------------------------------------------------------------------------------
    def _prefix_context(self, description: Description, domain: Domain, labels=None):
        """(base codec, the base's description with its prefixes, anchor and offset field or None) for a prefix decode.

        The anchor and offsets streams, when the description has them, lead: the base's prefixes are the header's with
        those streams less and their bits less. Only the streams up to the prefix are read by the base.
        """
        h, params, plan, _ = self._prepare(description, domain, labels)
        if params.get("mechanism") == "offset":  # the offsets stream is last: the base's prefixes are unchanged
            base = self._base_codec(params)
            return base, self._split_base(description, domain, params, plan.eps_q, h["prefixes"]), None
        anchored = params.get("anchor") == "means"
        k_off = int(params.get("offsets", 1))
        data = dict(description.streams)
        lead_names = (["anchor"] if anchored else []) + (["offsets"] if k_off > 1 else [])
        for name in lead_names:
            if name not in data:
                raise DescriptionError(f"the {name} stream is missing")
        lead = len(lead_names)
        abits = 8 * sum(len(data[n]) for n in lead_names)
        prefixes = [{**p, "streams": p["streams"] - lead, "bits": p["bits"] - abits} for p in h["prefixes"]]
        base = self._base_codec(params)
        base_desc = self._split_base(description, domain, params, plan.eps_q, prefixes)
        m = off = None
        if anchored:
            nb = _anchor_shape(domain, plan.kind, params["block"])
            m = _anchor_field(_anchor_codes(decode_ints(data["anchor"], plan.n_regions), nb), plan.labels,
                              2.0 * plan.b)
        if k_off > 1:
            off = self._decode_offsets(plan, data, k_off)
        field = None if m is None and off is None else _add_back(np.zeros(plan.labels.size), m, off)
        return base, base_desc, field

    def decode_prefix(
        self, description: Description, domain: Domain, level: int, *, labels=None, base_device: str = "cpu",
    ) -> np.ndarray:
        """The base's prediction from the leading streams of ``prefixes[level]`` (float64, field units, no residual,
        no projection), plus the anchor field when the description is anchored. A base without prefixes refuses."""
        self._check_base_device(description, base_device)
        base, base_desc, field = self._prefix_context(description, domain, labels)
        kw = base._device_kwargs(base_device)
        y = np.asarray(base.decode_prefix(base_desc, domain, level, **kw), dtype=np.float64).reshape(-1)
        if field is not None:
            y = y + field
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return y.reshape(want)


def recovery_inputs(description: Description, domain: Domain, *, labels=None, codec=None) -> dict[str, Any]:
    """The arrays of the product's recovery fixture: what the browser needs to reproduce the recovery.

    ``mechanism`` names it. Under the offsets the keys are ``prediction`` (p, float64), ``codes`` (q, int64),
    ``offsets`` (int64 index per region), ``offset_count`` (K), ``step`` (s), ``weights``, ``labels`` (int32),
    ``expected_v`` (float64, ``p + (s q + o)`` with ``o = (j - K // 2) s / K``), ``eps_q``, ``delta`` and ``tau``.
    Under the projection it returns ``v0`` (float64, after refinement), ``box`` (float64 per value), ``weights``
    (float64), ``labels`` (int32), ``targets`` (float64, R x K), ``expected_v`` (float64), ``expected_lambda``
    (float64, R x K) and ``iterations`` (int), plus
    ``eps_q``, ``delta``, ``tau`` and, for K = 3, ``coords`` (the points the functionals use).

    Descriptions of ``certified`` and of its subclasses (``tesela``) qualify. A description whose base carries trained
    state needs ``codec``, the instance holding that state (the default builds one from the header, stateless).
    """
    description.check_seal()
    h = description.header
    if codec is None:
        cls = _codec_class(h["codec"]["id"])
        if cls is None or not issubclass(cls, CertifiedCodec):
            raise DescriptionError(
                f"recovery inputs exist for 'certified' and 'tesela' descriptions, not {h['codec']['id']!r}"
            )
        try:
            codec = cls(**read_params(h["codec"]["id"], h["codec"]["params"]))
        except (KeyError, ValueError) as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
    elif not isinstance(codec, CertifiedCodec) or h["codec"]["id"] != codec.id:
        raise DescriptionError(f"recovery inputs of a {h['codec']['id']!r} description need a codec of that id")
    st = codec._reconstruct(description, domain, labels, None)
    plan = st["plan"]
    if "offsets" in st:
        return {
            "mechanism": "offset",
            "prediction": st["prediction"],
            "codes": st["codes"],
            "offsets": st["offsets"],
            "offset_count": int(st["offset_count"]),
            "step": float(st["step"]),
            "weights": plan.w.astype(np.float64),
            "labels": plan.labels.astype(np.int32),
            "expected_v": st["v"],
            "eps_q": float(plan.eps_q),
            "delta": float(plan.delta),
            "tau": float(plan.tau),
        }
    out = {
        "mechanism": "projection",
        "v0": st["v0"].astype(np.float64),
        "box": st["box"].astype(np.float64),
        "weights": plan.w.astype(np.float64),
        "labels": plan.labels.astype(np.int32),
        "targets": st["targets"].astype(np.float64),
        "expected_v": st["v"].astype(np.float64),
        "expected_lambda": st["lam"].astype(np.float64),
        "iterations": int(st["iterations"]),
        "eps_q": float(plan.eps_q),
        "delta": float(plan.delta),
        "tau": float(plan.tau),
    }
    if plan.k_func == 3:
        out["coords"] = np.asarray(plan.coords, dtype=np.float64)
    return out


# The baselines import this module's helpers, so they register once everything above exists.
from teselado import conserve_baselines as _baselines  # noqa: E402,F401
