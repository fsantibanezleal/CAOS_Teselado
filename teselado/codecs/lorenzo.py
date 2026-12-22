"""Lorenzo predictor on dual-quantized integer codes: exact first-order differences in int64."""
from __future__ import annotations

from typing import Any

import numpy as np

from teselado.codecs.base import Codec, register
from teselado.description import StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.quantize import dequantize, dual_quantize
from teselado.tree import point_order


@register
class LorenzoCodec(Codec):
    """Dual quantization, then ``q[i] - q[i-1]`` along every axis (1D, 2D and 3D Lorenzo by inclusion-exclusion).

    Non-grid domains scan the values in ``point_order(domain)`` and use the 1D form. Decoding is a cumulative sum
    along each axis, exact in int64.
    """

    id = "lorenzo"
    bit_exact_decode = True
    value_grid = True  # the reconstruction is dequantize(dual_quantize(x, eps), eps)

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        order = params.pop("order", 1)
        if params:
            raise ValueError(f"unknown lorenzo parameters {sorted(params)}")
        if isinstance(order, bool) or order != 1:
            raise ValueError(f"lorenzo order must be 1, got {order!r}")
        return {"order": 1}

    @staticmethod
    def _layout(domain: Domain):
        """(shape to difference over, permutation or None)."""
        if domain.kind in ("grid", "latlon"):
            return tuple(domain.shape), None
        return (domain.n_values,), point_order(domain)

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        shape, perm = self._layout(domain)
        q = dual_quantize(x, eps).reshape(-1)
        if perm is not None:
            q = q[perm]
        r = q.reshape(shape)
        for axis in range(r.ndim):
            r = np.diff(r, axis=axis, prepend=0)
        return [StreamSpec("residual", "residual", "ans-static", r.size, encode_ints(r.reshape(-1)))]

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        if "residual" not in streams:
            raise ValueError("the residual stream is missing")
        shape, perm = self._layout(domain)
        r = decode_ints(streams["residual"], domain.n_values).reshape(shape)
        for axis in range(r.ndim):
            r = np.cumsum(r, axis=axis, dtype=np.int64)
        q = r.reshape(-1)
        if perm is not None:
            out = np.empty_like(q)
            out[perm] = q
            q = out
        with np.errstate(over="ignore", invalid="ignore"):
            return dequantize(q, eps).astype(dtype).reshape(domain.shape if domain.shape is not None else (-1,))
