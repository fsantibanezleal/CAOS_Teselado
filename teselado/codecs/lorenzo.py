"""Lorenzo predictor (Ibarria et al. 2003, doi:10.1111/1467-8659.00681) on dual-quantized integer codes: exact
first-order differences in int64."""
from __future__ import annotations

from typing import Any

import numpy as np

from teselado.codecs.base import Codec, register
from teselado.description import StreamSpec
from teselado.domain import Domain
from teselado.quantize import dequantize, dual_quantize
from teselado.residual_coding import decode_codes, encode_codes, pop_mode, scan_layout


@register
class LorenzoCodec(Codec):
    """Dual quantization, then ``q[i] - q[i-1]`` along every axis (1D, 2D and 3D Lorenzo by inclusion-exclusion).

    Non-grid domains scan the values in ``point_order(domain)`` and use the 1D form. Decoding is a cumulative sum
    along each axis, exact in int64. ``residual_coding="adaptive"`` also tries the codes themselves and a few entropy
    classes (:mod:`teselado.residual_coding`); the default ``"plain"`` is one static table over the differences.
    """

    id = "lorenzo"
    bit_exact_decode = True
    value_grid = True  # the reconstruction is dequantize(dual_quantize(x, eps), eps)
    residual_grid = True  # the prediction is zero and the codes are dual_quantize(x, eps)

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        order = params.pop("order", 1)
        mode = pop_mode(params)
        if params:
            raise ValueError(f"unknown lorenzo parameters {sorted(params)}")
        if isinstance(order, bool) or order != 1:
            raise ValueError(f"lorenzo order must be 1, got {order!r}")
        return {"order": 1, **mode}

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        return [self.residual_stream(dual_quantize(x, eps), domain)]

    def residual_stream(self, q, domain: Domain) -> StreamSpec:
        q = np.asarray(q, dtype=np.int64).reshape(-1)
        coder, data = encode_codes(q, scan_layout(domain), differences=True, mode=self.residual_mode)
        return StreamSpec("residual", "residual", coder, int(q.size), data)

    def residual_layout(self, domain: Domain):
        return scan_layout(domain)

    def _prediction(self, streams, domain: Domain, eps: float, params) -> np.ndarray:
        return np.zeros(domain.n_values)

    def _codes(self, streams, domain: Domain, eps: float) -> np.ndarray:
        if "residual" not in streams:
            raise ValueError("the residual stream is missing")
        return decode_codes(streams["residual"], scan_layout(domain), differences=True)

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        q = self._codes(streams, domain, eps)
        with np.errstate(over="ignore", invalid="ignore"):
            out = self._prediction(streams, domain, eps, params) + dequantize(q, eps)
            return out.astype(dtype).reshape(domain.shape if domain.shape is not None else (-1,))
