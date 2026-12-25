"""The references the certified recovery is measured against.

* ``lsq-projection``: the classical equality-constrained least-squares correction of the base reconstruction,
  ``x = x0 - W^-1 G^T (G W^-1 G^T)^-1 (G x0 - b)``, with the quantized targets and their coding of ``certified``. It
  restores the region integrals to tau and does not hold the pointwise bound.
* ``tightened-bound``: the base codec at the bound ``min(eps, (tau - delta W_max) / W_max)``, so the pointwise bound
  alone implies every region integral within tau; no side streams.
* ``running-budget`` (Jiao et al., PVLDB 16(4):697-710, Section 5.2): every value gets the bound that the remaining
  budget of its region allows, and the level of that bound is coded.
* ``restore`` (QPET, PVLDB 18(8):2440-2453, Section 5.4): the base codec at a finer bound, then in every region out
  of tolerance source values are stored exactly until its integral is within it.
* ``offset-grid``: the base codec at the certified bound with the offset of every region chosen for rate alone, so
  no tolerance on any integral is held. It differs from the offset mechanism of ``certified`` only in the constraint.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from teselado.certify import (
    _Conserving,
    _default_delta,
    _int,
    _labels_sha256,
    _num,
    _offset_specs,
    _offset_values,
    _over_limit,
    _Plan,
    _slacks,
    _take,
    _weights_kind,
    _Wrapper,
    recording_base,
    regions_for,
)
from teselado.codecs.base import EscapeCoder, check_input, get, register
from teselado.description import Description, DescriptionError, StreamSpec, make_description
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.offsets import OFFSET_LIMIT, offset_count
from teselado.residual_coding import header_params, read_params
from teselado.tree import point_order


@register
class LsqProjectionCodec(_Conserving):
    """``lsq-projection``: base reconstruction plus the minimum weighted-norm correction onto the quantized targets.

    For one functional per region the correction is a uniform shift ``r_k / W_k``; with three, the weighted least
    squares solution of ``sum_i w_i phi(x_i) phi(x_i)^T lambda = r``. No box and no refinement: the pointwise bound of
    the base codec is not preserved, and ``decode`` returns what the correction computes.
    """

    id = "lsq-projection"

    def _solve(self, plan, v0, box, mhat, perturb):
        r = mhat - plan.moments(v0)
        k_func = plan.k_func
        jac = np.empty((plan.n_regions, k_func, k_func))
        for a in range(k_func):
            for b in range(a, k_func):
                jac[:, a, b] = jac[:, b, a] = np.bincount(
                    plan.labels, weights=plan.w * plan.phi[:, a] * plan.phi[:, b], minlength=plan.n_regions
                )
        jac += 1e-12 * plan.wk[:, None, None] * np.eye(k_func)
        lam = np.linalg.solve(jac, r[:, :, None])[:, :, 0]
        if perturb is not None:
            lam = np.asarray(perturb("lambda", lam), dtype=np.float64)
        return v0 + np.einsum("ij,ij->i", plan.phi, lam[plan.labels]), lam, 1


@register
class TightenedBoundCodec(_Wrapper):
    """``tightened-bound``: the base codec at ``min(eps, (tau - delta W_max) / W_max)``, no side streams.

    Every decoded value is then within eps' of the source, so a region integral is within ``eps' W_k <= tau - delta
    W_max`` of the source's; the price is the rate of the finer bound.
    """

    id = "tightened-bound"

    @staticmethod
    def _bound(plan: _Plan) -> float:
        return min(plan.eps, plan.tau_p / plan.w_max)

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
        plan = _Plan(params, domain, x.dtype, vmin, vmax, eps, tau, labels, kind, boxed=False)
        base = self._base_codec(params)
        with recording_base(base, params):
            base_desc = base.encode(x, domain, self._bound(plan))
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
            streams=self._join_base(base_desc),
        )
        y = self.decode(desc, domain, labels=labels).reshape(-1).astype(np.float64)
        xf = x.reshape(-1).astype(np.float64)
        err = np.abs(y - xf)
        if not (err <= eps).all():
            raise RuntimeError(
                f"pointwise bound violated at value {int(np.argmax(err))}: error {err.max():.6g} > {eps:.6g}"
            )
        d = np.abs(np.bincount(plan.labels, weights=plan.w * (y - xf), minlength=plan.n_regions))
        if not (d <= tau).all():
            raise RuntimeError(f"region {int(np.argmax(d))}: integral error {d.max():.6g} above tau {tau:.6g}")
        return desc

    def decode(self, description: Description, domain: Domain, *, labels=None, base_device: str = "cpu") -> np.ndarray:
        h = self._check_header(description, domain)
        self._check_base_device(description, base_device)
        try:
            params = type(self)._validate_params(read_params(self.id, h["codec"]["params"]))
        except (KeyError, ValueError) as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
        given = self._given_labels(params, labels)
        try:
            if h["conservation"] is None or params["delta"] is None:
                raise DescriptionError("the description lacks its conservation record or decoder tolerance")
            dtype = np.dtype(h["value"]["dtype"])
            plan = _Plan(params, domain, dtype, h["value"]["min"], h["value"]["max"], float(h["bound"]["eps"]),
                         float(h["conservation"]["tau"]), given, params["regions"], boxed=False)
            base_desc = self._split_base(description, domain, params, self._bound(plan))
            base = self._base_codec(params)
            out = base.decode(base_desc, domain, **base._device_kwargs(base_device))
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return np.asarray(out, dtype=dtype)


def _verify_both(plan: _Plan, x: np.ndarray, decoded: np.ndarray, eps: float, tau: float) -> None:
    """The encoder's check of its own decode: the bound at every value and every region integral within tau."""
    y = decoded.reshape(-1).astype(np.float64)
    xf = x.reshape(-1).astype(np.float64)
    err = np.abs(y - xf)
    if not (err <= eps).all():
        raise RuntimeError(
            f"pointwise bound violated at value {int(np.argmax(err))}: error {err.max():.6g} > {eps:.6g}"
        )
    d = np.abs(np.bincount(plan.labels, weights=plan.w * (y - xf), minlength=plan.n_regions))
    if not (d <= tau).all():
        raise RuntimeError(f"region {int(np.argmax(d))}: integral error {d.max():.6g} above tau {tau:.6g}")


class _Regional(_Wrapper):
    """Shared by the two published methods: the inputs, the plan, the reduced bound, the search and the header."""

    PER_HALVING = 1  # the steps of the search in one halving of the global bound

    def _search(self, plan, eps_q: float) -> tuple[float, ...]:
        """The exponents g that ``tighten="auto"`` tries: from 0 to 8, and past 8 up to the first at which
        ``eps' / 2**g <= tau_p / W_max``. There no region can leave its tolerance, so a larger g only refines."""
        need = math.ceil(self.PER_HALVING * math.log2(max(eps_q * plan.w_max / plan.tau_p, 1.0)))
        last = max(8 * self.PER_HALVING, min(need, 52 * self.PER_HALVING))
        return tuple(i / self.PER_HALVING for i in range(last + 1))

    def _prepare(self, values, domain, eps, tau, delta, value_range, labels):
        """(source field, eps, tau, params, plan, the bound left for the reconstruction)."""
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
        plan = _Plan(params, domain, x.dtype, vmin, vmax, eps, tau, labels, kind, boxed=False)
        eps_q = self._reduced(plan)
        if not eps_q > 0:
            raise ValueError(f"eps must exceed the decoder tolerance and the arithmetic guards ({eps - eps_q:.3g})")
        return x, eps, tau, params, plan, eps_q

    @staticmethod
    def _reduced(plan: _Plan) -> float:
        """eps' = eps less delta and the slack of the source dtype and of float arithmetic."""
        return plan.eps - plan.delta - plan.slack_val

    def _describe(self, params, domain, x, eps, tau, plan, eps_rel, value_range, streams) -> Description:
        return make_description(
            codec_id=self.id,
            params=header_params(params),
            domain=domain,
            dtype=x.dtype.name,
            value_min=float(x.min()),
            value_max=float(x.max()),
            eps=eps,
            eps_rel=self._eps_rel(eps, eps_rel, value_range),
            conservation={"tau": tau, "regions": plan.kind, "n_regions": plan.n_regions,
                          "weights": _weights_kind(domain)},
            streams=streams,
        )

    def _read(self, description: Description, domain: Domain, labels):
        """(params, plan, eps', dtype) of a description, everything the decoder derives from the header."""
        h = self._check_header(description, domain)
        try:
            params = type(self)._validate_params(read_params(self.id, h["codec"]["params"]))
        except (KeyError, ValueError) as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
        given = self._given_labels(params, labels)
        try:
            if h["conservation"] is None or params["delta"] is None:
                raise DescriptionError("the description lacks its conservation record or decoder tolerance")
            dtype = np.dtype(h["value"]["dtype"])
            plan = _Plan(params, domain, dtype, h["value"]["min"], h["value"]["max"], float(h["bound"]["eps"]),
                         float(h["conservation"]["tau"]), given, params["regions"], boxed=False)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        eps_q = self._reduced(plan)
        if not eps_q > 0:
            raise DescriptionError("the description leaves no bound after its decoder tolerance")
        return params, plan, eps_q, dtype


def _lorenzo_sweep(domain: Domain, rule: Callable[[int, float], float]) -> np.ndarray:
    """Run the first-order Lorenzo recursion over the visit order and return the values ``rule`` reconstructed.

    ``rule(i, p)`` gets the position ``i`` in visit order and the prediction ``p`` from the values already
    reconstructed (zero outside the domain), and returns the reconstruction of that value. Grids are visited in C order
    with the 1-D to 3-D predictor; meshes and point clouds along ``point_order(domain)`` with the 1-D one. Returns a
    float64 array in value order.
    """
    grid = domain.kind in ("grid", "latlon")
    shape = tuple(domain.shape) if grid else (domain.n_values,)
    padded = tuple(s + 1 for s in shape)  # one layer of zeros before the first value of every axis
    at = np.ravel_multi_index(tuple(i + 1 for i in np.indices(shape).reshape(len(shape), -1)), padded)
    # memoryviews index like lists, at 8 bytes an entry
    pos, y = memoryview(at), memoryview(np.zeros(int(np.prod(padded))))
    nd = len(shape)
    s1 = padded[-1]
    s0 = padded[-2] * s1 if nd == 3 else s1
    for i, j in enumerate(pos):
        if nd == 1:
            p = y[j - 1]
        elif nd == 2:
            p = y[j - 1] + y[j - s0] - y[j - s0 - 1]
        else:
            p = (y[j - 1] + y[j - s1] - y[j - s1 - 1] + y[j - s0] - y[j - s0 - 1] - y[j - s0 - s1]
                 + y[j - s0 - s1 - 1])
        y[j] = rule(i, p)
    visited = np.asarray(y)[at]
    if grid:
        return visited
    out = np.empty_like(visited)
    out[point_order(domain)] = visited
    return out


@register
class RunningBudgetCodec(_Regional):
    """``running-budget``: the running budget of Jiao et al., PVLDB 16(4):697-710, Section 5.2 and Algorithm 1,
    doi:10.14778/3574245.3574255.

    Values are visited in order (C order on grids, ``point_order`` on meshes and clouds) and predicted by the
    first-order Lorenzo predictor of the values already decoded. With ``k`` the region of value i, ``e_k`` the sum of
    ``w (v - u)`` over the values of k already visited, the bound is ``b = (tau_p - |e_k|) / (remaining weight of k,
    this value included)``; it is cut to ``eps'`` (eps less delta and the arithmetic slack) and rounded down to a level
    ``eps' level_base**-m``, the integer m being coded. Then ``q = rint((u - p) / (2 b))`` and ``v = p + 2 b q``.

    Parameters: ``level_base`` (default 2.0, above 1), ``early_share`` (1.0, the rule of the paper; 2.0 doubles b while
    more than half of the region's weight remains, the rule of the authors' plain-average class, here only for a value
    that weighs less than half of what remains), ``tighten``, ``regions``, ``block``, ``delta``.

    ``tighten`` sets the global bound of Section 5.1 of the paper, as in ``restore``: every bound is cut to
    ``eps' / 2**g`` instead of ``eps'`` and the levels count down from that. ``"auto"`` (default) encodes at
    g = 0, 1, ..., 8, and further when tau is small, up to the first g with ``eps' / 2**g <= tau_p / W_max`` (there no
    value needs a level), and keeps the fewest payload bits, a tie keeping the smaller g; a number g (0 to 52) fixes it.
    The header records g. The paper halves the global bound on a sample until the ratio drops; here the halvings are
    tried on the whole field, so the result is never larger than without them. A g whose bound is at or below the
    arithmetic floor, or too fine for float64, is skipped by ``"auto"`` and refused when it was asked for.

    Why both hold. Pointwise: ``|v - u| <= b <= eps'``. Integrals, ``|e_k| <= tau_p`` by induction: if it holds before a
    value of weight w in a region whose remaining weight is ``r >= w``, then after it
    ``|e_k| <= |e_k| + w b <= |e_k| + (w / r) (tau_p - |e_k|) <= tau_p``; with the doubled bound ``w / r`` becomes
    ``2 w / r < 1``. The absolute value is needed: the paper prints the signed ``e_k``, under which a region can end
    well above its tolerance. With ``early_share`` 1 the bound never falls below ``tau_p / W_k``. A bound that would
    fall under the arithmetic floor is raised to it, which the induction does not cover. When an accumulated error then
    ends above ``tau_p``, the sweep is run again with the budget ``tau_p - floor W_max``: with bounds raised to the
    floor, ``|e_k| <= budget + floor (weight visited)``, so it ends within ``tau_p``. A budget that is not positive
    raises ValueError with the tau that would do.

    Streams: ``levels`` and ``residual``, both ``ans-static``.
    """

    id = "running-budget"

    @classmethod
    def _validate_own(cls, params):
        level_base = _num(_take(params, "level_base", 2.0), "level_base", lo=1.0, strict_lo=True)
        early = _num(_take(params, "early_share", 1.0), "early_share")
        if early not in (1.0, 2.0):
            raise ValueError(f"early_share must be 1.0 or 2.0, got {early}")
        g = _take(params, "tighten", "auto")
        if g != "auto":
            g = _num(g, "tighten", lo=0.0, hi=52.0)
        return {"level_base": level_base, "early_share": early, "tighten": g}

    @classmethod
    def _finish_params(cls, out, base_inst):
        if out["base"] != "lorenzo":
            raise ValueError("running-budget has its own predictor and takes no base codec")
        if header_params(out)["base_params"] != header_params({"base_params": get("lorenzo").params})["base_params"]:
            raise ValueError("running-budget has its own predictor and takes no base_params")

    def encode(
        self, values, domain: Domain, eps: float, *, tau: float | None = None, delta: float | None = None,
        eps_rel: float | None = None, value_range: tuple[float, float] | None = None, labels=None,
    ) -> Description:
        x, eps, tau, params, plan, eps_q = self._prepare(values, domain, eps, tau, delta, value_range, labels)
        n = domain.n_values
        order = point_order(domain)
        lab = memoryview(plan.labels[order])
        w = memoryview(plan.w[order])
        u = memoryview(x.reshape(-1).astype(np.float64)[order])
        # the remaining weight of each region at every visit, summed backwards: never below the weight of the value
        acc = [0.0] * plan.n_regions
        left = memoryview(np.zeros(n))
        for i in range(n - 1, -1, -1):
            acc[lab[i]] += w[i]
            left[i] = acc[lab[i]]
        half = [a / 2 for a in acc]
        base, lbase = params["level_base"], math.log(params["level_base"])
        double = params["early_share"] == 2.0
        floor = plan.slack_val  # a smaller bound would not survive float64
        level_array, code_array = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
        levels, codes = memoryview(level_array), memoryview(code_array)

        def sweep(top: float, budget: float) -> float:
            """One pass with the global bound ``top``: fills the levels and codes, returns the largest ``|e_k|``."""
            e = [0.0] * plan.n_regions

            def rule(i: int, p: float) -> float:
                k = lab[i]
                rest = left[i]
                b = (budget - abs(e[k])) / rest if rest > 0 else top
                if double and rest > half[k] and 2 * w[i] < rest:
                    b *= 2
                m = 0
                if b < top:
                    b = max(b, floor)
                    if b < top:
                        m = max(math.ceil(math.log(top / b) / lbase), 0)
                        while m > 0 and top * base ** -(m - 1) <= b:
                            m -= 1
                        while top * base**-m > b:
                            m += 1
                bound = top * base**-m
                scaled = (u[i] - p) / (2.0 * bound) if bound > 0 else math.inf
                if not abs(scaled) <= 2.0**52:
                    raise ValueError(
                        f"the bound of a value is too fine for float64: level_base {base:g} is too coarse or tau too "
                        "small"
                    )
                q = round(scaled)
                v = p + 2.0 * bound * q
                levels[i], codes[i] = m, q
                e[k] += w[i] * (v - u[i])
                return v

            _lorenzo_sweep(domain, rule)
            return max(abs(a) for a in e)

        auto = params["tighten"] == "auto"
        best = refused = close = None  # ``close``: tau at the guards, the refusal that says what to change
        for g in self._search(plan, eps_q) if auto else (params["tighten"],):
            top = eps_q * 2.0**-g
            try:
                if not top > floor:
                    raise ValueError(
                        f"tighten {g:g} puts the global bound {top:.3g} at or below the arithmetic floor {floor:.3g}"
                    )
                if sweep(top, plan.tau_p) > plan.tau_p:
                    budget = plan.tau_p - floor * plan.w_max
                    if not budget > 0:
                        need = (plan.delta + plan.slack_int + floor) * plan.w_max * (1 + 1e-6)
                        close = ValueError(
                            f"tau {tau:.6g} is too close to the arithmetic guards for running-budget; a tau of at "
                            f"least {need!r} would do"
                        )
                        raise close
                    sweep(top, budget)
            except ValueError as exc:
                if not auto:
                    raise
                refused = exc
                continue
            streams = [
                StreamSpec("levels", "side", "ans-static", n, encode_ints(level_array)),
                StreamSpec("residual", "residual", "ans-static", n, encode_ints(code_array)),
            ]
            bits = sum(len(s.data) for s in streams)
            if best is None or bits < best[0]:
                best = (bits, float(g), streams)
        if best is None:
            raise close or refused
        _, params["tighten"], streams = best
        desc = self._describe(params, domain, x, eps, tau, plan, eps_rel, value_range, streams)
        _verify_both(plan, x, self.decode(desc, domain, labels=labels), eps, tau)
        return desc

    def decode(self, description: Description, domain: Domain, *, labels=None) -> np.ndarray:
        params, _, eps_q, dtype = self._read(description, domain, labels)
        data = dict(description.streams)
        if params["tighten"] == "auto":
            raise DescriptionError("the description lacks its tighten exponent")
        if "levels" not in data or "residual" not in data:
            raise DescriptionError("the levels and residual streams are both needed")
        try:
            levels = decode_ints(data["levels"], domain.n_values)
            codes = decode_ints(data["residual"], domain.n_values)
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        if levels.min() < 0:
            raise DescriptionError("a level is negative")
        base = params["level_base"]
        top = eps_q * 2.0 ** -params["tighten"]
        bounds = {int(m): top * base ** -int(m) for m in np.unique(levels)}
        if not all(b > 0 for b in bounds.values()):
            raise DescriptionError("a level is beyond the range of float64")
        levels, codes = memoryview(levels), memoryview(codes)
        out = _lorenzo_sweep(domain, lambda i, p: p + 2.0 * bounds[levels[i]] * codes[i])
        return out.astype(dtype).reshape(domain.shape if domain.shape is not None else (domain.n_values,))


def _restored_values(x: np.ndarray, y: np.ndarray, plan: _Plan) -> np.ndarray:
    """The ascending indices of the values to store exactly, ``x`` the source and ``y`` the base's decode (float64).

    In every region whose integral error E is beyond tau_p, the values are taken by their contribution to E (largest
    first, the lower index on a tie) until what remains is within tau_p. A value already exact contributes nothing and
    is never taken.
    """
    d = plan.w * (y - x)
    total = np.bincount(plan.labels, weights=d, minlength=plan.n_regions)
    keep: list[np.ndarray] = []
    for k in np.flatnonzero(np.abs(total) > plan.tau_p):
        members = plan.order[plan.starts[k] : plan.starts[k] + plan.counts[k]]
        members = members[d[members] != 0]
        ranked = members[np.argsort(-np.sign(total[k]) * d[members], kind="stable")]
        # what remains after the first m are restored, summed from the far end: exactly zero when all are
        rest = np.append(np.cumsum(d[ranked][::-1])[::-1], 0.0)
        m = 1 + int(np.flatnonzero(np.abs(rest[1:]) <= plan.tau_p)[0])
        keep.append(ranked[:m])
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, dtype=np.int64)


@register
class RestoreCodec(_Regional):
    """``restore``: the validate-and-restore step of QPET, PVLDB 18(8):2440-2453, Section 5.4,
    doi:10.14778/3742728.3742739 (Algorithm 4 of the paper tunes the global bound, which this codec does not do by its
    rule but by encoding).

    The base codec runs at ``eps_b``; then in every region whose integral is out of ``tau_p`` the source values are
    stored one by one, those that contribute most to the excess first, until it is inside. The pointwise bound is that
    of the base (``eps_b <= eps'``) and a stored value is exact; a region that is left alone or has been restored is
    within tolerance, so both guarantees hold.

    Parameters: ``base`` (default ``lorenzo``) and ``base_params``; ``tighten``: ``"auto"`` (default) tries
    ``eps_b = eps' / 2**g`` for g = 0, 1/2, ..., 8, and further when tau is small, up to the first g with
    ``eps_b <= tau_p / W_max`` (there no region needs a stored value), and keeps the fewest payload bits, a tie keeping
    the smaller g; a number g (0 to 52) fixes it. The header records g. ``regions``, ``block``, ``delta``. The size is a
    jagged function of the bound, because which regions fall out of tolerance changes with it, so the search takes half
    steps.

    Streams: the base's, then ``restored`` with the layout of ``EscapeCoder`` (empty when no region is restored).
    """

    id = "restore"
    PER_HALVING = 2

    @classmethod
    def _validate_own(cls, params):
        g = _take(params, "tighten", "auto")
        if g != "auto":
            g = _num(g, "tighten", lo=0.0, hi=52.0)
        return {"tighten": g}

    def encode(
        self, values, domain: Domain, eps: float, *, tau: float | None = None, delta: float | None = None,
        eps_rel: float | None = None, value_range: tuple[float, float] | None = None, labels=None,
    ) -> Description:
        x, eps, tau, params, plan, eps_q = self._prepare(values, domain, eps, tau, delta, value_range, labels)
        base = self._base_codec(params)
        flat = x.reshape(-1)
        xf = flat.astype(np.float64)
        auto = params["tighten"] == "auto"
        best = refused = None
        for g in self._search(plan, eps_q) if auto else (params["tighten"],):
            trial = {**params, "tighten": g}
            try:
                with recording_base(base, trial):
                    base_desc = base.encode(x, domain, eps_q * 2.0**-g)
            except ValueError as exc:
                if not auto:
                    raise
                refused = exc  # a bound too fine for the base: the larger ones stand
                continue
            y = base.decode(base_desc, domain).reshape(-1).astype(np.float64)
            keep = _restored_values(xf, y, plan)
            data = EscapeCoder.encode(keep, flat[keep])
            bits = base_desc.payload_bits + 8 * len(data)
            if best is None or bits < best[0]:
                best = (bits, trial, base_desc, keep.size, data)
        if best is None:
            raise refused
        _, params, base_desc, count, data = best
        streams = self._join_base(base_desc) + [StreamSpec("restored", "side", "raw", int(count), data)]
        desc = self._describe(params, domain, x, eps, tau, plan, eps_rel, value_range, streams)
        _verify_both(plan, x, self.decode(desc, domain, labels=labels), eps, tau)
        return desc

    def decode(self, description: Description, domain: Domain, *, labels=None, base_device: str = "cpu") -> np.ndarray:
        self._check_base_device(description, base_device)
        params, _, eps_q, dtype = self._read(description, domain, labels)
        data = dict(description.streams)
        if params["tighten"] == "auto" or "restored" not in data:
            raise DescriptionError("the description lacks its tighten exponent or its restored stream")
        try:
            base_desc = self._split_base(description, domain, params, eps_q * 2.0 ** -params["tighten"])
            base = self._base_codec(params)
            out = base.decode(base_desc, domain, **base._device_kwargs(base_device))
            idx, vals = EscapeCoder.decode(data["restored"], dtype)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        flat = np.array(out, dtype=dtype).reshape(-1)
        if idx.size:
            if idx[0] < 0 or idx[-1] >= flat.size or np.any(np.diff(idx) <= 0):
                raise DescriptionError("the restored indices are not increasing indices of the domain")
            flat[idx] = vals
        return flat.reshape(domain.shape if domain.shape is not None else (domain.n_values,))


@register
class OffsetGridCodec(_Wrapper):
    """``offset-grid``: the base codec at ``eps - delta - slack``, every region on the offset of the base's quantizer
    that codes cheapest, no tolerance on the integrals.

    Parameters: ``base`` (default ``lorenzo``; it needs a residual grid) and ``base_params``, ``regions``, ``block``,
    ``delta``, ``offset_count`` (None: the count ``certified`` takes for the same ``tau``, so ``encode`` then needs
    ``tau``). Only the pointwise bound is guaranteed (and verified); the description carries no conservation record.
    """

    id = "offset-grid"
    supports_conservation = False

    @classmethod
    def _validate_own(cls, params):
        count = _take(params, "offset_count", None)
        return {"offset_count": None if count is None else _int(count, "offset_count", 1)}

    @classmethod
    def _finish_params(cls, out, base_inst):
        if not base_inst.residual_grid:
            raise ValueError(f"offset-grid needs a base codec with a residual grid; {out['base']!r} has none")

    @staticmethod
    def _eps_q(params, dtype, vmin, vmax, eps) -> float:
        slack, _ = _slacks(dtype, vmin, vmax, eps, params["delta"], 1)
        eps_q = eps - params["delta"] - slack
        if not eps_q > 0:
            raise ValueError(f"eps must exceed the decoder tolerance and the arithmetic guards ({eps - eps_q:.3g})")
        return eps_q

    def encode(
        self, values, domain: Domain, eps: float, *, tau: float | None = None, delta: float | None = None,
        eps_rel: float | None = None, value_range: tuple[float, float] | None = None, labels=None,
    ) -> Description:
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
        lab, n_regions = regions_for(domain, kind, params["block"], labels)
        eps_q = self._eps_q(params, x.dtype, vmin, vmax, eps)
        k = params["offset_count"]
        if k is not None and tau is not None:
            raise ValueError("offset-grid takes tau only to set the offset count: give tau or offset_count, not both")
        plan = None
        if k is None:
            if tau is None:
                raise ValueError(f"codec {self.id!r} needs tau to take the offset count, or an offset_count")
            plan = _Plan(params, domain, x.dtype, vmin, vmax, eps, _num(tau, "tau", lo=0.0, strict_lo=True), labels,
                         kind)
            k = offset_count(plan.eps_q, plan.w_max, plan.tau_p)
        if k > OFFSET_LIMIT:
            margin = 0.0 if plan is None else (plan.delta + plan.slack_int) * plan.w_max
            raise _over_limit(k, eps_q if plan is None else plan.eps_q, 0.0 if plan is None else plan.w_max,
                              None if plan is None else plan.tau_p, margin, params["offset_count"], "")
        base = self._base_codec(params)
        with recording_base(base, params):
            base_desc, specs = _offset_specs(base, x, domain, eps_q, domain.weights(), lab, n_regions, k, None, "rate")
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
            conservation=None,
            streams=specs,
            prefixes=base_desc.header["prefixes"],
        )
        err = np.abs(self.decode(desc, domain, labels=labels).reshape(-1).astype(np.float64) - x.reshape(-1))
        if not (err <= eps).all():
            raise RuntimeError(
                f"pointwise bound violated at value {int(np.argmax(err))}: error {err.max():.6g} > {eps:.6g}"
            )
        return desc

    def decode(self, description: Description, domain: Domain, *, labels=None, base_device: str = "cpu") -> np.ndarray:
        h = self._check_header(description, domain)
        self._check_base_device(description, base_device)
        try:
            params = type(self)._validate_params(read_params(self.id, h["codec"]["params"]))
        except (KeyError, ValueError) as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
        given = self._given_labels(params, labels)
        try:
            if params["delta"] is None or params["offset_count"] is None:
                raise DescriptionError("the description lacks its decoder tolerance or offset_count")
            dtype = np.dtype(h["value"]["dtype"])
            lab, n_regions = regions_for(domain, params["regions"], params["block"], given)
            eps_q = self._eps_q(params, dtype, h["value"]["min"], h["value"]["max"], float(h["bound"]["eps"]))
            base = self._base_codec(params)
            base_desc = self._split_base(description, domain, params, eps_q)
            with base._on_device(base_device):
                st = _offset_values(base, base_desc, description, domain, lab, n_regions, eps_q, params["offset_count"])
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return st["v"].astype(dtype).reshape(domain.shape if domain.shape is not None else (domain.n_values,))


__all__: list[Any] = [
    "LsqProjectionCodec", "OffsetGridCodec", "RestoreCodec", "RunningBudgetCodec", "TightenedBoundCodec",
]
