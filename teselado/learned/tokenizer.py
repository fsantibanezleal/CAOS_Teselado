"""Convolutional tokenizers on 2D grids: VQ-VAE, FSQ and residual FSQ, each followed by an error-bounded residual.

One implementation, parametrised by the quantizer. The encoder maps the padded, range-scaled field to a latent grid
(``downsample`` in {4, 8}), the quantizer turns every latent position into one symbol (``rfsq``: one symbol per
quantizer), and the decoder rebuilds a prediction from the symbols alone; the residual of the source against that
prediction is coded at eps (``code_residual``) and what float rounding still leaves outside eps goes to the escapes.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from teselado.codecs.base import check_input, register
from teselado.codecs.residual import check_patch_param, code_residual, decode_residual
from teselado.description import Description, DescriptionError, StreamSpec, seal
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.learned.base import LearnedCodec, pop_precision, relative_l2
from teselado.learned.nets import (
    LEVELS,
    GridAutoencoder,
    decode_context,
    deterministic_cpu,
    module_input,
    pad_field,
    scale_in,
    scale_out,
)
from teselado.residual_coding import pop_mode, read_params, scan_layout

CROP = 64


def _levels(params: dict[str, Any]) -> list[int]:
    lv = params.pop("levels", list(LEVELS))
    if not isinstance(lv, (list, tuple)) or not 1 <= len(lv) <= 16 or any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 2 <= int(v) <= 64 for v in lv
    ):
        raise ValueError(f"levels must be 1 to 16 integers in [2, 64], got {lv!r}")
    return [int(v) for v in lv]


class _GridTokenizer(LearnedCodec):
    """The shared implementation; subclasses fix ``id`` and the quantizer-specific parameters."""

    default_batch = 32
    quantizer = ""
    residual_grid = True

    @classmethod
    def _extra_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        sha = cls._pop_state_sha(params)
        f = params.pop("downsample", 8)
        if isinstance(f, bool) or f not in (4, 8):
            raise ValueError(f"downsample must be 4 or 8, got {f!r}")
        width = check_patch_param(params, "width", 64, 8, 256)
        if width % 8:
            raise ValueError(f"width must be a multiple of 8 (GroupNorm groups), got {width}")
        out: dict[str, Any] = {"downsample": int(f), "width": width, **cls._extra_params(params), **pop_mode(params),
                               **pop_precision(params)}
        if params:
            raise ValueError(f"unknown {cls.id} parameters {sorted(params)}")
        if sha is not None:
            out["state_sha256"] = sha
        return out

    # network ------------------------------------------------------------------------------------------------------
    def _qkw(self) -> dict[str, Any]:
        raise NotImplementedError

    def _build_module(self) -> GridAutoencoder:
        p = self._params
        return GridAutoencoder(self.quantizer, p["downsample"], p["width"], p["latent_dim"], **self._qkw())

    @property
    def n_quantizers(self) -> int:
        return 1

    @property
    def stream_names(self) -> list[str]:
        return ["symbols"]

    def _latent_shape(self, domain: Domain) -> tuple[int, int]:
        f = self._params["downsample"]
        return tuple(-(-n // f) for n in domain.shape)  # type: ignore[return-value]

    def _padded(self, u: np.ndarray, domain: Domain) -> torch.Tensor:
        xs = scale_in(pad_field(u, domain.kind, self._params["downsample"]), self._lo, self._hi)
        return torch.from_numpy(np.ascontiguousarray(xs))[None, None]

    def _indices(self, u: np.ndarray, domain: Domain, module) -> np.ndarray:
        """The symbols of the field, shape (h * w, Q), int64."""
        with deterministic_cpu():
            idx = module.encode_indices(self._padded(u, domain))
        return idx[0].reshape(-1, idx.shape[-1]).numpy().astype(np.int64)

    def _predict(self, idx: np.ndarray, domain: Domain, module, nq: int) -> np.ndarray:
        """The prediction in field units (float64) from the first ``nq`` symbol planes; the encoder and the decoder
        both go through this function, on the same padded shape, with the network of :meth:`_decoder`."""
        h, w = self._latent_shape(domain)
        t = torch.from_numpy(np.ascontiguousarray(idx)).reshape(1, h, w, -1)
        with decode_context(module):
            y = module.decode_indices(module_input(t, module), nq)
        H, W = domain.shape
        return scale_out(y[0, 0, :H, :W].double().cpu().numpy(), self._lo, self._hi)

    def _read_symbols(self, streams: dict[str, bytes], domain: Domain, nq: int) -> np.ndarray:
        h, w = self._latent_shape(domain)
        cols = []
        for name in self.stream_names[:nq]:
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
            s = decode_ints(streams[name], h * w)
            if s.size and (int(s.min()) < 0 or int(s.max()) >= self._module.quant.codebook_size):
                raise ValueError(f"the {name} stream holds a symbol outside the codebook")
            cols.append(s)
        full = np.full((h * w, self.n_quantizers), -1, dtype=np.int64)
        full[:, :nq] = np.stack(cols, axis=1)
        return full

    # codec --------------------------------------------------------------------------------------------------------
    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        module = self._need_module(domain)
        u = x.astype(np.float64)
        idx = self._indices(u, domain, module)
        specs = [
            StreamSpec(name, "symbols", "ans-static", int(idx.shape[0]), encode_ints(idx[:, q]))
            for q, name in enumerate(self.stream_names)
        ]
        pred = self._predict(idx, domain, self._decoder(self._params), self.n_quantizers)
        return specs + code_residual(u, pred, eps, scan_layout(domain), self.residual_mode)

    def _prediction(self, streams, domain: Domain, eps: float, params) -> np.ndarray:
        self._need_module(domain, params)
        idx = self._read_symbols(streams, domain, self.n_quantizers)
        return self._predict(idx, domain, self._decoder(params), self.n_quantizers)

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        pred = self._prediction(streams, domain, eps, params)
        return decode_residual(pred, streams, eps, scan_layout(domain)).astype(dtype)

    # training -----------------------------------------------------------------------------------------------------
    def _prepare(self, fields, domain, lo, hi, val_domains=None):
        H, W = domain.shape
        crop = (min(CROP, H), min(CROP, W))
        padded = [-(-n // self._params["downsample"]) * self._params["downsample"] for n in crop]
        return {"crop": crop, "padded": tuple(padded)}

    def _train_batch(self, ctx, fields, domain, rng, batch, lo, hi):
        ch, cw = ctx["crop"]
        H, W = domain.shape
        f = self._params["downsample"]
        out = np.empty((batch, 1, *ctx["padded"]), dtype=np.float32)
        for i in range(batch):
            k = int(rng.integers(len(fields)))
            r0, c0 = int(rng.integers(0, H - ch + 1)), int(rng.integers(0, W - cw + 1))
            a = np.asarray(fields[k][r0 : r0 + ch, c0 : c0 + cw], dtype=np.float64)
            if not np.isfinite(a).all():
                raise ValueError(f"training field {k} has non-finite values")
            out[i, 0] = scale_in(pad_field(a, domain.kind, f), lo, hi)
        return torch.from_numpy(out)

    def _train_loss(self, module, batch):
        y, qloss, _ = module(batch)
        return torch.mean((y - batch) ** 2) + qloss

    def _validate(self, module, ctx, fields, domain, lo, hi, device):
        errs, codes = [], []
        with torch.no_grad():
            for a in fields:
                u = np.asarray(a, dtype=np.float64)
                padded = pad_field(u, domain.kind, self._params["downsample"])
                x = torch.from_numpy(np.ascontiguousarray(scale_in(padded, lo, hi)))
                y, _, idx = module(x[None, None].to(device))
                H, W = u.shape
                errs.append(relative_l2(scale_out(y[0, 0, :H, :W].double().cpu().numpy(), lo, hi), u))
                codes.append(idx.reshape(-1, idx.shape[-1])[:, 0].cpu().numpy())
        out = {"rel_l2": float(np.mean(errs))}
        if self.quantizer == "vqvae":
            counts = np.bincount(np.concatenate(codes), minlength=module.quant.codebook_size).astype(np.float64)
            p = counts[counts > 0] / counts.sum()
            out["codebook_usage"] = float((counts > 0).sum() / module.quant.codebook_size)
            out["perplexity"] = float(math.exp(-(p * np.log(p)).sum()))
        return out


@register
class VqVaeCodec(_GridTokenizer):
    """Convolutional VQ-VAE tokenizer: one codebook symbol per latent position.

    VectorQuantize with an exponential-moving-average codebook (decay 0.99), k-means initialisation on the first
    training batch, dead-code replacement (threshold 2) and commitment weight 0.25; the straight-through estimator of
    the original model (no rotation trick). ``codebook_size`` defaults to 512, ``latent_dim`` to 32.
    """

    id = "vqvae"
    quantizer = "vqvae"

    @classmethod
    def _extra_params(cls, params):
        return {
            "latent_dim": check_patch_param(params, "latent_dim", 32, 1, 512),
            "codebook_size": check_patch_param(params, "codebook_size", 512, 2, 65536),
        }

    def _qkw(self):
        return {"codebook_size": self._params["codebook_size"]}


@register
class FsqCodec(_GridTokenizer):
    """Convolutional finite-scalar-quantization tokenizer: the latent is rounded per channel to ``levels`` values
    (default [8, 5, 5, 5], 1000 codes), one symbol per latent position; no codebook and no auxiliary loss."""

    id = "fsq"
    quantizer = "fsq"

    @classmethod
    def _extra_params(cls, params):
        lv = _levels(params)
        return {"latent_dim": check_patch_param(params, "latent_dim", len(lv), 1, 512), "levels": lv}

    def _qkw(self):
        return {"levels": self._params["levels"]}


@register
class ResidualFsqCodec(_GridTokenizer):
    """Residual FSQ tokenizer: ``num_quantizers`` (default 4) FSQ stages, each quantizing the residual of the previous
    one, one symbol stream per stage (``symbols.q0`` to ``symbols.q3``). Training drops the later stages at random, so
    every prefix of stages decodes: ``decode_prefix`` rebuilds the prediction from the leading streams only, and the
    header ``prefixes`` record the payload bits and a measured bound of every prefix (the prediction without the
    residual) rounded up to the grid eps * 2^(k/8).
    """

    id = "rfsq"
    quantizer = "rfsq"

    @classmethod
    def _extra_params(cls, params):
        lv = _levels(params)
        return {
            "latent_dim": check_patch_param(params, "latent_dim", len(lv), 1, 512),
            "levels": lv,
            "num_quantizers": check_patch_param(params, "num_quantizers", 4, 1, 8),
        }

    def _qkw(self):
        return {"levels": self._params["levels"], "num_quantizers": self._params["num_quantizers"]}

    @property
    def n_quantizers(self) -> int:
        return self._params["num_quantizers"]

    @property
    def stream_names(self) -> list[str]:
        return [f"symbols.q{q}" for q in range(self.n_quantizers)]

    def _read_network(self, description: Description, domain: Domain):
        """The network the description's header names, after checking its state."""
        try:
            params = type(self)._validate_params(read_params(self.id, description.header["codec"]["params"]))
        except ValueError as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
        self._need_module(domain, params)
        return self._decoder(params)

    def _decode_prefix(self, description: Description, domain: Domain, level: int) -> np.ndarray:
        """The prediction (float64, field units, no residual) rebuilt from the leading streams of ``prefixes[level]``.

        Only those streams are read: replacing any later stream changes nothing.
        """
        description.check_seal()
        h = description.header
        if h["codec"]["id"] != self.id:
            raise DescriptionError(f"codec mismatch: description is {h['codec']['id']!r}, this codec is {self.id!r}")
        if h["domain"]["sha256"] != domain.sha256():
            raise DescriptionError("domain mismatch: the description was written on a different domain (hash differs)")
        entry = next((p for p in h["prefixes"] if p["level"] == level), None)
        if entry is None:
            raise DescriptionError(f"the description has no prefix level {level}")
        module = self._read_network(description, domain)
        nq = int(entry["streams"])
        lead = list(description.streams[:nq])
        if [n for n, _ in lead] != self.stream_names[:nq]:
            raise DescriptionError(f"prefix level {level} does not start with the streams {self.stream_names[:nq]}")
        try:
            idx = self._read_symbols(dict(lead), domain, nq)
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the prefix streams: {exc}") from exc
        return self._predict(idx, domain, module, nq)

    def encode(self, values, domain, eps, *, eps_rel=None, value_range=None, conservation=None):
        desc = super().encode(
            values, domain, eps, eps_rel=eps_rel, value_range=value_range, conservation=conservation
        )
        x = check_input(values, domain, eps).astype(np.float64)
        errs = [
            float(np.abs(x - self.decode_prefix_streams(desc, domain, q + 1)).max()) for q in range(self.n_quantizers)
        ]
        e = float(eps)
        worst = 0.0
        bounds: list[float] = []
        for err in reversed(errs):  # a suffix maximum: the bounds never increase with the level
            worst = max(worst, err)
            bounds.append(_grid_up(worst, e))
        bounds.reverse()
        sizes = [len(d) for _, d in desc.streams]
        desc.header["prefixes"] = [
            {"level": q, "streams": q + 1, "bits": 8 * sum(sizes[: q + 1]), "bound": bounds[q]}
            for q in range(self.n_quantizers)
        ]
        desc.header = seal(desc.header)
        desc.validate()
        return desc

    def decode_prefix_streams(self, description: Description, domain: Domain, nq: int) -> np.ndarray:
        description.check_seal()
        module = self._read_network(description, domain)
        idx = self._read_symbols(dict(description.streams[:nq]), domain, nq)
        return self._predict(idx, domain, module, nq)


def _grid_up(err: float, eps: float) -> float:
    """The smallest value of the grid eps * 2^(k/8), k an integer, that is at least ``err`` (0 for no error)."""
    if err <= 0.0:
        return 0.0
    k = math.ceil(8.0 * math.log2(err / eps) - 1e-9)
    while eps * 2.0 ** (k / 8.0) < err:
        k += 1
    return eps * 2.0 ** (k / 8.0)
