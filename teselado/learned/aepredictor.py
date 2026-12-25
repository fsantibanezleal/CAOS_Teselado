"""Autoencoder prediction inside the error-bounded quantizer (the AE-SZ scheme) on 2D grids.

The field is cut into blocks of 32 x 32. A small convolutional autoencoder maps a block to 16 latent values, quantized
uniformly with ``latent_step`` (in the scaled units of the state) and entropy coded. Per block the encoder keeps the
cheaper of two ways to code the block against the error bound eps: the block-local Lorenzo predictor on the dual
quantized values, or the autoencoder prediction followed by the dual-quantized residual; one flag per block goes to
the ``select`` stream. "Cheaper" is the empirical entropy of the block's residual codes (plus the latent cost of an
autoencoder block, estimated from the field's latent histogram).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from teselado.codecs.base import register
from teselado.codecs.residual import check_patch_param
from teselado.description import StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints, empirical_entropy_bits, encode_ints
from teselado.learned.base import LearnedCodec, pop_precision, relative_l2
from teselado.learned.nets import (
    decode_context,
    deterministic_cpu,
    groups,
    module_input,
    pad_field,
    scale_in,
    scale_out,
)
from teselado.quantize import dequantize, dual_quantize

B = 32
RATE_WEIGHT = 2e-4  # weight of the latent magnitude (in steps) in the training loss, a proxy of the latent rate


class BlockAutoencoder(nn.Module):
    """A block of 32 x 32 to ``latent`` values and back: three strided convolutions, a linear layer, the mirror."""

    def __init__(self, width: int = 32, latent: int = 16) -> None:
        super().__init__()
        c = width
        self.width = c
        enc: list[nn.Module] = [nn.Conv2d(1, c, 3, padding=1), nn.SiLU()]
        dec: list[nn.Module] = []
        for _ in range(3):
            enc += [nn.Conv2d(c, c, 3, stride=2, padding=1), nn.GroupNorm(groups(c), c), nn.SiLU()]
            dec += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1),
                    nn.GroupNorm(groups(c), c), nn.SiLU()]
        self.enc = nn.Sequential(*enc)
        self.to_latent = nn.Linear(c * 16, latent)
        self.from_latent = nn.Linear(latent, c * 16)
        self.dec = nn.Sequential(*dec, nn.Conv2d(c, 1, 3, padding=1))

    def encode(self, x):
        return self.to_latent(self.enc(x).flatten(1))

    def decode(self, z):
        return self.dec(F.silu(self.from_latent(z)).reshape(z.shape[0], self.width, 4, 4))

    def forward(self, x, step: float):
        z = self.encode(x)
        zq = z + (torch.round(z / step) * step - z).detach()  # straight-through rounding
        return self.decode(zq), z


def _lorenzo(q: np.ndarray) -> np.ndarray:
    r = q
    for axis in range(r.ndim):
        r = np.diff(r, axis=axis, prepend=0)
    return r


def _unlorenzo(r: np.ndarray) -> np.ndarray:
    for axis in range(r.ndim):
        r = np.cumsum(r, axis=axis, dtype=np.int64)
    return r


def _slices(H: int, W: int) -> list[tuple[slice, slice]]:
    return [(slice(r, min(r + B, H)), slice(c, min(c + B, W))) for r in range(0, H, B) for c in range(0, W, B)]


@register
class AePredictorCodec(LearnedCodec):
    """Per block of 32 x 32: block-local Lorenzo or autoencoder prediction, whichever codes the block in fewer bits.

    Streams: ``select`` (one flag per block, 1 = autoencoder), ``symbols`` (16 quantized latent values of every
    autoencoder block), ``residual`` (the dual-quantized codes of every block in block order: the Lorenzo difference
    of the codes, or the residual against the autoencoder prediction) and ``escapes``. Parameters: ``width`` (default
    32), ``latent_dim`` (16), ``latent_step`` (0.05 in the scaled units) and the fixed ``block`` (32).
    """

    id = "ae-predictor"
    default_batch = 64

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        sha = cls._pop_state_sha(params)
        width = check_patch_param(params, "width", 32, 8, 128)
        if width % 8:
            raise ValueError(f"width must be a multiple of 8 (GroupNorm groups), got {width}")
        out: dict[str, Any] = {
            "block": check_patch_param(params, "block", B, B, B),
            "width": width,
            "latent_dim": check_patch_param(params, "latent_dim", 16, 2, 128),
        }
        step = params.pop("latent_step", 0.05)
        if isinstance(step, bool) or not isinstance(step, (int, float)) or not 1e-4 <= float(step) <= 10.0:
            raise ValueError(f"latent_step must be a number in [1e-4, 10], got {step!r}")
        out["latent_step"] = float(step)
        out.update(pop_precision(params))
        if params:
            raise ValueError(f"unknown ae-predictor parameters {sorted(params)}")
        if sha is not None:
            out["state_sha256"] = sha
        return out

    def _build_module(self) -> BlockAutoencoder:
        return BlockAutoencoder(self._params["width"], self._params["latent_dim"])

    # blocks -------------------------------------------------------------------------------------------------------
    def _block_tensor(self, u: np.ndarray, domain: Domain) -> torch.Tensor:
        xs = scale_in(pad_field(u, domain.kind, B), self._lo, self._hi)
        gh, gw = xs.shape[0] // B, xs.shape[1] // B
        blocks = xs.reshape(gh, B, gw, B).transpose(0, 2, 1, 3).reshape(gh * gw, 1, B, B)
        return torch.from_numpy(np.ascontiguousarray(blocks))

    def _decode_rows(self, module, qz: np.ndarray) -> np.ndarray:
        """Predictions (m, 32, 32) in field units for latent integers (m, L); the one place a decoder pass runs."""
        z = module_input(torch.from_numpy(qz.astype(np.float64) * self._params["latent_step"]), module)
        with decode_context(module):
            y = module.decode(z)
        return scale_out(y[:, 0].double().cpu().numpy(), self._lo, self._hi)

    def _canvas(self, module, qz_ae: np.ndarray, rows: np.ndarray, domain: Domain) -> np.ndarray:
        """The prediction field (zero outside autoencoder blocks) from the latents of the blocks ``rows``."""
        H, W = domain.shape
        gh, gw = -(-H // B), -(-W // B)
        canvas = np.zeros((gh, gw, B, B))
        if rows.size:
            canvas.reshape(gh * gw, B, B)[rows] = self._decode_rows(module, qz_ae)
        return canvas.transpose(0, 2, 1, 3).reshape(gh * B, gw * B)[:H, :W]

    # codec --------------------------------------------------------------------------------------------------------
    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        module = self._need_module(domain)
        u = x.astype(np.float64)
        H, W = u.shape
        step = self._params["latent_step"]
        L = self._params["latent_dim"]
        with deterministic_cpu():
            z = module.encode(self._block_tensor(u, domain)).double().numpy()
        qz = np.rint(z / step).astype(np.int64)
        n = qz.shape[0]
        decoder = self._decoder(self._params)
        cand = self._canvas(decoder, qz, np.arange(n), domain)  # every block as an autoencoder block, for the choice
        lat_bits = empirical_entropy_bits(qz) / qz.size
        slices = _slices(H, W)
        lor = [_lorenzo(dual_quantize(u[s], eps)) for s in slices]
        flags = np.zeros(n, dtype=np.int64)
        for b, s in enumerate(slices):
            ae = dual_quantize(u[s] - cand[s], eps)
            if empirical_entropy_bits(ae) + L * lat_bits < empirical_entropy_bits(lor[b]):
                flags[b] = 1
        rows = np.flatnonzero(flags)
        pred = self._canvas(decoder, qz[rows], rows, domain)  # the prediction the decoder rebuilds
        codes = [dual_quantize(u[s] - pred[s], eps).reshape(-1) if flags[b] else lor[b].reshape(-1)
                 for b, s in enumerate(slices)]
        return [
            StreamSpec("select", "side", "ans-static", n, encode_ints(flags)),
            StreamSpec("symbols", "symbols", "ans-static", int(rows.size * L), encode_ints(qz[rows].reshape(-1))),
            StreamSpec("residual", "residual", "ans-static", H * W, encode_ints(np.concatenate(codes))),
        ]

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        self._need_module(domain, params)
        for name in ("select", "symbols", "residual"):
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
        H, W = domain.shape
        L = params["latent_dim"]
        slices = _slices(H, W)
        flags = decode_ints(streams["select"], len(slices))
        if flags.size and (int(flags.min()) < 0 or int(flags.max()) > 1):
            raise ValueError("the select stream holds a flag other than 0 or 1")
        rows = np.flatnonzero(flags)
        qz = decode_ints(streams["symbols"], rows.size * L).reshape(rows.size, L)
        pred = self._canvas(self._decoder(params), qz, rows, domain)
        codes = decode_ints(streams["residual"], H * W)
        out = np.empty((H, W))
        pos = 0
        for b, s in enumerate(slices):
            shape = (s[0].stop - s[0].start, s[1].stop - s[1].start)
            c = codes[pos : pos + shape[0] * shape[1]].reshape(shape)
            pos += shape[0] * shape[1]
            out[s] = pred[s] + dequantize(c, eps) if flags[b] else dequantize(_unlorenzo(c), eps)
        return out.astype(dtype)

    # training -----------------------------------------------------------------------------------------------------
    def _train_batch(self, ctx, fields, domain, rng, batch, lo, hi):
        H, W = domain.shape
        out = np.empty((batch, 1, B, B), dtype=np.float32)
        for i in range(batch):
            k = int(rng.integers(len(fields)))
            a = np.asarray(fields[k], dtype=np.float64)
            if H < B or W < B:
                a = pad_field(a, domain.kind, B)
            r0, c0 = int(rng.integers(0, a.shape[0] - B + 1)), int(rng.integers(0, a.shape[1] - B + 1))
            crop = a[r0 : r0 + B, c0 : c0 + B]
            if not np.isfinite(crop).all():
                raise ValueError(f"training field {k} has non-finite values")
            out[i, 0] = scale_in(crop, lo, hi)
        return torch.from_numpy(out)

    def _train_loss(self, module, batch):
        step = self._params["latent_step"]
        y, z = module(batch, step)
        return torch.mean((y - batch) ** 2) + RATE_WEIGHT * torch.mean(torch.abs(z) / step)

    def _validate(self, module, ctx, fields, domain, lo, hi, device):
        step = self._params["latent_step"]
        errs = []
        with torch.no_grad():
            for a in fields:
                u = np.asarray(a, dtype=np.float64)
                xs = scale_in(pad_field(u, domain.kind, B), lo, hi)
                gh, gw = xs.shape[0] // B, xs.shape[1] // B
                blocks = torch.from_numpy(np.ascontiguousarray(
                    xs.reshape(gh, B, gw, B).transpose(0, 2, 1, 3).reshape(gh * gw, 1, B, B))).to(device)
                y, _ = module(blocks, step)
                y = y[:, 0].double().cpu().numpy().reshape(gh, gw, B, B).transpose(0, 2, 1, 3).reshape(gh * B, gw * B)
                errs.append(relative_l2(scale_out(y[: u.shape[0], : u.shape[1]], lo, hi), u))
        return {"rel_l2": float(np.mean(errs))}
