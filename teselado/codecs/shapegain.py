"""Shape-gain vector quantization of patches: a codebook of unit shapes, a quantized gain, an error-bounded residual."""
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
from teselado.quantize import lloyd
from teselado.residual_coding import pop_mode, scan_layout


@register
class ShapeGainVqCodec(TrainableMixin, Codec):
    """Patch mean, then ``g_hat * codeword`` with the codeword chosen by inner product, then a bounded residual.

    ``fit`` runs the generalised Lloyd algorithm (``lloyd``) with ``2**codebook_bits`` codes on the unit-norm
    mean-removed training patches and renormalizes the codewords to unit norm, so that the inner-product choice is the
    nearest codeword and ``g * codeword`` has the patch's energy. A patch whose gain code is zero carries no shape: its
    index is not written, so the ``symbols.index`` stream holds one index per patch with a non-zero gain.
    """

    id = "shape-gain-vq"
    bit_exact_decode = False
    residual_grid = True

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        sha = cls._pop_state_sha(params)
        patch = check_patch_param(params, "patch", 8, 2, 32)
        bits = check_patch_param(params, "codebook_bits", 8, 1, 16)
        mode = pop_mode(params)
        if params:
            raise ValueError(f"unknown shape-gain-vq parameters {sorted(params)}")
        out: dict[str, Any] = {"patch": patch, "codebook_bits": bits, **mode}
        if sha is not None:
            out["state_sha256"] = sha
        return out

    def _state_meta(self) -> dict[str, Any]:
        return {"codebook_bits": self._params["codebook_bits"]}

    def _fit_state(self, patches: np.ndarray, seed: int) -> dict[str, np.ndarray]:
        centered = patches - patches.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        keep = norms > 1e-12 * max(float(norms.max()), 1e-300)
        shapes = centered[keep] / norms[keep, None]
        k = 2 ** self._params["codebook_bits"]
        if shapes.shape[0] < k:
            raise ValueError(
                f"shape-gain-vq with {self._params['codebook_bits']} codebook bits needs at least {k} non-constant "
                f"training patches, got {shapes.shape[0]}: add training fields or lower codebook_bits"
            )
        book, _, _ = lloyd(shapes, k, seed=seed)
        nrm = np.linalg.norm(book, axis=1, keepdims=True)
        book = np.where(nrm > 0, book / np.maximum(nrm, 1e-300), book)
        return {"codebook": book}

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        self._need_state(domain)
        P = self._params["patch"]
        book = self._state["codebook"]
        grid = patch_grid(domain.shape, P)
        u = x.astype(np.float64)
        patches = extract_patches(u, P)
        mean_bytes, mhat = encode_means(patches.mean(axis=1), grid, eps)
        centered = patches - mhat[:, None]
        unit = eps * P
        gain_q = np.rint(np.linalg.norm(centered, axis=1) / unit).astype(np.int64)
        nz = gain_q != 0
        index = np.zeros(patches.shape[0], dtype=np.int64)
        index[nz] = np.argmax(centered[nz] @ book.T, axis=1)  # ties go to the lowest index
        pred = assemble_patches(mhat[:, None] + (gain_q * unit)[:, None] * book[index], domain.shape, P)
        res = code_residual(u, pred, eps, scan_layout(domain), self.residual_mode)[0]
        return [
            StreamSpec("side", "side", "raw", 0, b""),
            StreamSpec("symbols.mean", "symbols", "ans-static", int(mhat.size), mean_bytes),
            StreamSpec("symbols.gain", "symbols", "ans-static", int(gain_q.size), encode_ints(gain_q)),
            StreamSpec("symbols.index", "symbols", "ans-static", int(nz.sum()), encode_ints(index[nz])),
            res,
        ]

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        pred = self._prediction(streams, domain, eps, params)
        return decode_residual(pred, streams, eps, scan_layout(domain)).astype(dtype)

    def _prediction(self, streams, domain: Domain, eps: float, params) -> np.ndarray:
        self._need_state(domain, params)
        for name in ("symbols.mean", "symbols.gain", "symbols.index", "residual"):
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
        P = params["patch"]
        book = self._state["codebook"]
        grid = patch_grid(domain.shape, P)
        n = int(np.prod(grid))
        mhat = decode_means(streams["symbols.mean"], grid, eps)
        gain_q = decode_ints(streams["symbols.gain"], n)
        nz = gain_q != 0
        idx = decode_ints(streams["symbols.index"], int(nz.sum()))
        if idx.size and (idx.min() < 0 or idx.max() >= book.shape[0]):
            raise ValueError("a shape index lies outside the codebook")
        index = np.zeros(n, dtype=np.int64)
        index[nz] = idx
        return assemble_patches(mhat[:, None] + (gain_q * (eps * P))[:, None] * book[index], domain.shape, P)
