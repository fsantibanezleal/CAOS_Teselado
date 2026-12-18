"""The certified projection on torch: the decoder platform beside the numpy reference of :mod:`teselado.certify`.

``project_torch`` computes ``v = v0 + clip(phi^T lambda_k, -b, b)`` in float64 on the CPU or on CUDA. K = 1 is the same
exact solve as ``teselado.certify._solve_k1`` (two stable sorts, one cumulative sum, the segment search and the
saturation, with no loop over regions); K = 3 is the same per-region semismooth Newton as ``_newton_region``, with the
same constants. The pointwise bound ``|v - u| <= b + eps_q + delta`` holds whatever lambda the platform computes; the
integral guarantee needs lambda within the solver tolerance, which this port reproduces from the numpy one.

The module needs torch (``pip install "teselado[learned]"``); the core imports it lazily, only for ``backend="torch"``.
"""
from __future__ import annotations

import numpy as np
import torch

from teselado.certify import _check_projection_inputs, _functionals

_MAX_ITER = 50
_TOL = 1e-12
_F64 = torch.float64


def check_device(device) -> torch.device:
    """The torch device, or a ``ValueError`` when it is not usable here (never a silent fallback to the CPU)."""
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"unknown torch device {device!r}") from exc
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"device {str(device)!r} needs CUDA, which torch cannot see on this machine")
    if dev.type not in ("cpu", "cuda"):
        raise ValueError(f"the projection runs on 'cpu' or 'cuda', not {str(device)!r}")
    return dev


class _Regions:
    """The label order and segment lengths shared by every per-region sum (sorted sums, so the result is deterministic
    on CUDA as well: no atomic accumulation)."""

    def __init__(self, labels: torch.Tensor, n_regions: int):
        self.n_regions = n_regions
        self.perm = torch.argsort(labels, stable=True)
        self.counts = torch.bincount(labels, minlength=n_regions)

    def sum(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return torch.zeros(self.n_regions, dtype=_F64, device=x.device)
        return torch.segment_reduce(x[self.perm], "sum", lengths=self.counts)


def _solve_k1(r, w, labels, reg: _Regions, box):
    """Per region the lambda with ``sum w clip(lambda, -b, b) = r`` (saturating at the box edge when out of reach)."""
    n_regions = reg.n_regions
    dev = r.device
    sign = torch.where(r < 0, -1.0, 1.0).to(_F64)
    t = r.abs()
    o1 = torch.argsort(box, stable=True)
    order = o1[torch.argsort(labels[o1], stable=True)]  # by region, then by box: two stable sorts
    lab, b, ww = labels[order], box[order], w[order]
    counts = reg.counts
    starts = torch.cumsum(counts, 0) - counts
    wtot = reg.sum(w)
    cw, cwb = torch.cumsum(ww, 0), torch.cumsum(ww * b, 0)
    prev = torch.clamp(starts - 1, min=0)
    off_w = torch.where(starts > 0, cw[prev], torch.zeros((), dtype=_F64, device=dev))
    off_b = torch.where(starts > 0, cwb[prev], torch.zeros((), dtype=_F64, device=dev))
    wc = cw - off_w[lab]  # weight of the entries up to and including this one, within its region
    a = cwb - off_b[lab]
    f = a + b * (wtot[lab] - wc)  # f(mu) at the breakpoint b_j
    hit = torch.nonzero(f >= t[lab]).reshape(-1)
    mu = torch.zeros(n_regions, dtype=_F64, device=dev)
    reached = torch.zeros(n_regions, dtype=torch.bool, device=dev)
    if hit.numel():
        lab_hit = lab[hit]
        first = torch.ones_like(lab_hit, dtype=torch.bool)
        first[1:] = lab_hit[1:] != lab_hit[:-1]  # hit is ascending and lab non-decreasing: the first hit of a region
        regions, j = lab_hit[first], hit[first]
        has_prev = j > starts[regions]
        jp = torch.clamp(j - 1, min=0)
        zero = torch.zeros((), dtype=_F64, device=dev)
        f_prev = torch.where(has_prev, f[jp], zero)
        b_prev = torch.where(has_prev, b[jp], zero)
        wc_prev = torch.where(has_prev, wc[jp], zero)
        slope = wtot[regions] - wc_prev
        safe = torch.where(slope > 0, slope, torch.ones_like(slope))
        step = torch.where(slope > 0, (t[regions] - f_prev) / safe, zero)
        mu[regions] = torch.minimum(b_prev + torch.clamp(step, min=0.0), b[j])
        reached[regions] = True
    last = torch.nonzero(counts > 0).reshape(-1)
    top = torch.zeros(n_regions, dtype=_F64, device=dev)
    top[last] = b[starts[last] + counts[last] - 1]  # the largest box of the region
    mu = torch.where(reached, mu, top)
    return sign * mu


def _newton_region(P, ww, bb, r):
    """Semismooth Newton with Armijo backtracking on one region; returns (lambda, scaled residual, iterations)."""
    k_func = P.shape[1]
    scale = (ww * bb) @ P.abs()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    wk = float(ww.sum())
    eye = torch.eye(k_func, dtype=_F64, device=P.device)
    lam = torch.zeros(k_func, dtype=_F64, device=P.device)

    def resid(lm):
        return P.T @ (ww * torch.minimum(torch.maximum(P @ lm, -bb), bb)) - r

    g = resid(lam)
    nrm = float((g.abs() / scale).max())
    it = 0
    while it < _MAX_ITER and nrm > _TOL:
        it += 1
        active = (P @ lam).abs() < bb
        pa = P[active]
        jac = (pa.T * ww[active]) @ pa + 1e-12 * wk * eye
        try:
            d = torch.linalg.solve(jac, g)
        except RuntimeError:  # singular system
            d = torch.linalg.pinv(jac) @ g
        alpha = 1.0
        accepted = False
        while alpha > 1e-10:
            new = lam - alpha * d
            gn = resid(new)
            nn = float((gn.abs() / scale).max())
            if nn <= (1.0 - 1e-4 * alpha) * nrm:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        lam, g, nrm = new, gn, nn
    return lam, nrm, it


def _solve_newton(phi, w, labels, reg: _Regions, box, r):
    counts = reg.counts.tolist()
    ends = np.cumsum(counts)
    lam = torch.zeros((reg.n_regions, phi.shape[1]), dtype=_F64, device=phi.device)
    iters = 0
    for k in range(reg.n_regions):
        if counts[k] == 0:
            continue
        sl = reg.perm[int(ends[k]) - counts[k] : int(ends[k])]
        lam[k], _, it = _newton_region(phi[sl], w[sl], box[sl], r[k])
        iters = max(iters, it)
    return lam, iters


def project_torch(
    v0, w, labels, n_regions, targets, box, functionals=1, coords=None, *, device="cpu"
) -> tuple[np.ndarray, np.ndarray, int]:
    """:func:`teselado.certify.project` on torch (float64, ``device`` ``"cpu"`` or ``"cuda"``).

    Numpy arrays in; ``(v, lambda (R, K), iterations)`` out as numpy float64. K = 1 is the exact solve and K = 3 the
    semismooth Newton of the numpy reference, with its constants (50 iterations, scaled tolerance 1e-12). A region
    whose target is out of reach saturates at the box edge.
    """
    dev = check_device(device)
    v0, w, labels, targets, box = _check_projection_inputs(v0, w, labels, n_regions, targets, box, functionals)
    phi_np, _ = _functionals(coords, w, labels, n_regions, functionals)  # the functionals of the values, on the CPU
    n = v0.size
    if n == 0:
        return v0.copy(), np.zeros((n_regions, functionals)), 1 if functionals == 1 else 0
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=_F64, device=dev)  # noqa: E731
    v0_t, w_t, box_t, phi, tgt = t(v0), t(w), t(box), t(phi_np), t(targets)
    lab = torch.as_tensor(labels, dtype=torch.int64, device=dev)
    reg = _Regions(lab, n_regions)
    mom = torch.stack([reg.sum(w_t * phi[:, j] * v0_t) for j in range(functionals)], dim=1)
    r = tgt - mom
    if functionals == 1:
        lam = _solve_k1(r[:, 0], w_t, lab, reg, box_t)[:, None]
        iters = 1
    else:
        lam, iters = _solve_newton(phi, w_t, lab, reg, box_t, r)
    shift = torch.minimum(torch.maximum((phi * lam[lab]).sum(dim=1), -box_t), box_t)
    return (v0_t + shift).cpu().numpy(), lam.cpu().numpy(), int(iters)
