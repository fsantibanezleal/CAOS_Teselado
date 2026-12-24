"""The references the certified recovery is measured against.

* ``lsq-projection``: the classical equality-constrained least-squares correction of the base reconstruction,
  ``x = x0 - W^-1 G^T (G W^-1 G^T)^-1 (G x0 - b)``, with the quantized targets and their coding of ``certified``. It
  restores the region integrals to tau and does not hold the pointwise bound.
* ``tightened-bound``: the base codec at the bound ``min(eps, (tau - delta W_max) / W_max)``, so the pointwise bound
  alone implies every region integral within tau; no side streams.
* ``offset-grid``: the base codec at the certified bound with the offset of every region chosen for rate alone, so
  no tolerance on any integral is held. It differs from the offset mechanism of ``certified`` only in the constraint.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from teselado.certify import (
    _Conserving,
    _default_delta,
    _int,
    _labels_sha256,
    _num,
    _offset_specs,
    _offset_values,
    _Plan,
    _slacks,
    _take,
    _weights_kind,
    _Wrapper,
    regions_for,
)
from teselado.codecs.base import check_input, get, register
from teselado.description import Description, DescriptionError, make_description
from teselado.domain import Domain
from teselado.offsets import offset_count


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
        base = get(params["base"], **params["base_params"])
        base_desc = base.encode(x, domain, self._bound(plan))
        desc = make_description(
            codec_id=self.id,
            params=params,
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

    def decode(self, description: Description, domain: Domain, *, labels=None) -> np.ndarray:
        h = self._check_header(description, domain)
        try:
            params = type(self)._validate_params(dict(h["codec"]["params"]))
        except ValueError as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
        given = self._given_labels(params, labels)
        try:
            if h["conservation"] is None or params["delta"] is None:
                raise DescriptionError("the description lacks its conservation record or decoder tolerance")
            dtype = np.dtype(h["value"]["dtype"])
            plan = _Plan(params, domain, dtype, h["value"]["min"], h["value"]["max"], float(h["bound"]["eps"]),
                         float(h["conservation"]["tau"]), given, params["regions"], boxed=False)
            base_desc = self._split_base(description, domain, params, self._bound(plan))
            out = get(params["base"], **params["base_params"]).decode(base_desc, domain)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return np.asarray(out, dtype=dtype)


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
        if k is None:
            if tau is None:
                raise ValueError(f"codec {self.id!r} needs tau to take the offset count, or an offset_count")
            plan = _Plan(params, domain, x.dtype, vmin, vmax, eps, _num(tau, "tau", lo=0.0, strict_lo=True), labels,
                         kind)
            k = offset_count(plan.eps_q, plan.w_max, plan.tau_p)
        base = self._base_codec(params)
        guarded = hasattr(base, "_wrapper_params")  # a base whose encoder may record the tree it kept
        if guarded:
            base._wrapper_params = params
        try:
            base_desc, specs = _offset_specs(
                base, x, domain, eps_q, domain.weights(), lab, n_regions, k, None, "rate"
            )
        finally:
            if guarded:
                base._wrapper_params = None
        params["offset_count"] = k
        desc = make_description(
            codec_id=self.id,
            params=params,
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

    def decode(self, description: Description, domain: Domain, *, labels=None) -> np.ndarray:
        h = self._check_header(description, domain)
        try:
            params = type(self)._validate_params(dict(h["codec"]["params"]))
        except ValueError as exc:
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
            st = _offset_values(base, base_desc, description, domain, lab, n_regions, eps_q, params["offset_count"])
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return st["v"].astype(dtype).reshape(domain.shape if domain.shape is not None else (domain.n_values,))


__all__: list[Any] = ["LsqProjectionCodec", "OffsetGridCodec", "TightenedBoundCodec"]
