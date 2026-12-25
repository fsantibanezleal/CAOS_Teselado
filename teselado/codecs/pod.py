"""Patch codec on principal components: a basis fitted on training patches, per-field choice of components and step."""
from __future__ import annotations

from typing import Any

import numpy as np

from teselado.codecs.base import Codec, register
from teselado.codecs.residual import (
    TrainableMixin,
    assemble_patches,
    check_patch_param,
    code_residual,
    decode_means,
    decode_residual,
    encode_means,
    extract_patches,
    patch_grid,
)
from teselado.description import StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.residual_coding import pop_mode, scan_layout

_KS = (0, 1, 2, 4, 8, 16, 32)  # numbers of components tried
_STEPS = (0.5, 1.0, 2.0, 4.0)  # coefficient step, in units of eps times the patch side


def _predict(mhat: np.ndarray, coefs: np.ndarray, k: int, step: float, basis: np.ndarray) -> np.ndarray:
    """Patch predictions (n, D): the decoded mean plus the first k components scaled by the coefficients."""
    pred = np.repeat(mhat[:, None], basis.shape[0], axis=1)
    if k:
        pred += (coefs.astype(np.float64) * step) @ basis[:, :k].T
    return pred


@register
class PatchPcaCodec(TrainableMixin, Codec):
    """Patch means, then the leading principal directions of the mean-removed patches, then an error-bounded residual.

    ``fit`` keeps the right singular vectors (float64, sign fixed) of the mean-removed training patches. Per field the
    encoder tries every number of components k in (0, 1, 2, 4, 8, 16, 32) up to ``max_components`` and every
    coefficient step in (0.5, 1, 2, 4) x eps x patch, keeps the pair with the fewest payload bits and writes it in the
    two-byte ``side`` stream (k, index of the step). Only real values are coded: edge patches are zero-padded.
    """

    id = "patch-pca"
    bit_exact_decode = False
    residual_grid = True

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        sha = cls._pop_state_sha(params)
        patch = check_patch_param(params, "patch", 8, 2, 32)
        comps = check_patch_param(params, "max_components", 32, 1, 512)
        mode = pop_mode(params)
        if params:
            raise ValueError(f"unknown patch-pca parameters {sorted(params)}")
        out: dict[str, Any] = {"patch": patch, "max_components": comps, **mode}
        if sha is not None:
            out["state_sha256"] = sha
        return out

    def _state_meta(self) -> dict[str, Any]:
        return {"max_components": self._params["max_components"]}

    def _fit_state(self, patches: np.ndarray, seed: int) -> dict[str, np.ndarray]:
        centered = patches - patches.mean(axis=1, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        width = min(self._params["max_components"], vt.shape[0])
        basis = vt[:width].T.copy()
        for j in range(basis.shape[1]):  # a fixed sign: the largest entry of a direction is positive
            if basis[np.argmax(np.abs(basis[:, j])), j] < 0:
                basis[:, j] = -basis[:, j]
        return {"basis": basis}

    def _candidates(self) -> list[tuple[int, int]]:
        width = self._state["basis"].shape[1]
        top = min(self._params["max_components"], width)
        out = [(0, 0)]
        for k in _KS[1:]:
            if k <= top:
                out += [(k, si) for si in range(len(_STEPS))]
        return out

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        self._need_state(domain)
        P = self._params["patch"]
        basis = self._state["basis"]
        grid = patch_grid(domain.shape, P)
        u = x.astype(np.float64)
        patches = extract_patches(u, P)
        mean_bytes, mhat = encode_means(patches.mean(axis=1), grid, eps)
        centered = patches - mhat[:, None]
        best = None
        for k, si in self._candidates():
            step = _STEPS[si] * eps * P
            coefs = np.zeros((patches.shape[0], 0), dtype=np.int64)
            if k:
                coefs = np.rint(centered @ basis[:, :k] / step).astype(np.int64)
            pred = assemble_patches(_predict(mhat, coefs, k, step, basis), domain.shape, P)
            res = code_residual(u, pred, eps)[0]
            coef_bytes = encode_ints(coefs.reshape(-1))
            total = len(coef_bytes) + len(res.data)
            if best is None or total < best[0]:
                best = (total, k, si, coef_bytes, res, coefs.size, pred)
        _, k, si, coef_bytes, res, ncoef, pred = best
        if self.residual_mode != "plain":  # the pair is chosen on the plain residual, so it codes no more than plain
            res = code_residual(u, pred, eps, scan_layout(domain), self.residual_mode)[0]
        return [
            StreamSpec("side", "side", "raw", 2, bytes([k, si])),
            StreamSpec("symbols.mean", "symbols", "ans-static", int(mhat.size), mean_bytes),
            StreamSpec("symbols.coef", "symbols", "ans-static", int(ncoef), coef_bytes),
            res,
        ]

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        pred = self._prediction(streams, domain, eps, params)
        return decode_residual(pred, streams, eps, scan_layout(domain)).astype(dtype)

    def _prediction(self, streams, domain: Domain, eps: float, params) -> np.ndarray:
        self._need_state(domain, params)
        for name in ("side", "symbols.mean", "symbols.coef", "residual"):
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
        P = params["patch"]
        basis = self._state["basis"]
        side = streams["side"]
        if len(side) != 2:
            raise ValueError("the side stream must hold 2 bytes")
        k, si = side[0], side[1]
        if k > basis.shape[1] or si >= len(_STEPS) or (k and k not in _KS):
            raise ValueError(f"the side stream names {k} components and step {si}, outside the state")
        grid = patch_grid(domain.shape, P)
        n = int(np.prod(grid))
        mhat = decode_means(streams["symbols.mean"], grid, eps)
        coefs = decode_ints(streams["symbols.coef"], n * k).reshape(n, k)
        step = _STEPS[si] * eps * P
        return assemble_patches(_predict(mhat, coefs, k, step, basis), domain.shape, P)
