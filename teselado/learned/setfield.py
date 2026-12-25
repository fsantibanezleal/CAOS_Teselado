"""Set-field tokenizer on any 2D domain: a set encoder, finite scalar quantization and a FiLM-conditioned sine decoder.

A fixed tessellation cuts the domain into patches: blocks of ``patch`` x ``patch`` cells on grids and
latitude-longitude grids, k-d tree leaves of at most ``leaf`` points on meshes and point clouds. Per patch the point
coordinates are mapped to [-1, 1]^2 of the patch's bounding box. The set encoder (Fourier features of the
coordinates concatenated with the value, a 3-layer MLP, mean pooling) gives z in R^6, quantized by FSQ to one symbol
per patch; the decoder is a SIREN on the Fourier features of the coordinate, each layer modulated by FiLM from the
dequantized z. The patch mean is coded apart (uniform quantization at eps, ``side`` stream) and the network models the
deviation from it: input and output are the deviations times 2 / (hi - lo), the prediction is mean + output *
(hi - lo) / 2. The residual against that prediction goes through the error-bounded residual step.

A fit stores (lo, hi) = (-s, s), so the deviations are divided by s, their root mean square over the training fields,

    s = sqrt( sum_k sum_p sum_{i in p} (x_k[i] - mean_p(x_k))^2 / N ),

with k over the training fields, p over the patches of each field's own tessellation (padding excluded), mean_p the
mean of the patch and N the number of values counted; s = 1 when every patch is constant. A state trained by an earlier
release stores the value range of its training fields and decodes with it unchanged.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from vector_quantize_pytorch import FSQ

from teselado.codecs.base import register
from teselado.codecs.residual import (
    check_patch_param,
    code_residual,
    decode_means,
    decode_residual,
    encode_means,
    patch_grid,
)
from teselado.description import StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.learned.base import DomainCache, LearnedCodec, distinct_domains, pop_precision, relative_l2
from teselado.learned.nets import decode_context, deterministic_cpu, module_input, span_of
from teselado.quantize import dequantize, dual_quantize
from teselado.residual_coding import pop_mode, scan_layout
from teselado.tree import KdTree

LEVELS = (8, 8, 8, 5, 5, 5)
N_FREQ = 16
SIGMA = 3.0
OMEGA0 = 30.0
CHUNK = 256  # patches per network pass, the same in the encoder and the decoder


class SetFieldNet(nn.Module):
    """Set encoder to z in R^6, FSQ, and a SIREN decoder with FiLM conditioning."""

    def __init__(self, width: int = 128, siren_width: int = 64) -> None:
        super().__init__()
        self.register_buffer("b_enc", torch.randn(N_FREQ, 2) * SIGMA)
        self.register_buffer("b_dec", torch.randn(N_FREQ, 2) * SIGMA)
        self.mlp = nn.Sequential(
            nn.Linear(2 * N_FREQ + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.norm = nn.LayerNorm(width)  # keeps z spread over the FSQ range from the first step
        self.head = nn.Linear(width, len(LEVELS))
        self.fsq = FSQ(levels=list(LEVELS), dim=len(LEVELS))
        self.layers = nn.ModuleList(
            [nn.Linear(2 * N_FREQ, siren_width), nn.Linear(siren_width, siren_width),
             nn.Linear(siren_width, siren_width)]
        )
        self.films = nn.ModuleList([nn.Linear(len(LEVELS), 2 * siren_width) for _ in range(3)])
        self.out = nn.Linear(siren_width, 1)
        self._siren_init()

    def _siren_init(self) -> None:
        with torch.no_grad():
            for i, lin in enumerate(self.layers):
                n = lin.in_features
                bound = 1.0 / n if i == 0 else math.sqrt(6.0 / n) / OMEGA0
                lin.weight.uniform_(-bound, bound)
            n = self.out.in_features
            self.out.weight.uniform_(-math.sqrt(6.0 / n) / OMEGA0, math.sqrt(6.0 / n) / OMEGA0)
            for film in self.films:
                film.weight.normal_(0.0, 0.02)
                film.bias.zero_()

    @staticmethod
    def fourier(c, b):
        a = 2.0 * math.pi * (c @ b.t())
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)

    def encode(self, coords, vals, mask):
        """z (B, 6) from coords (B, L, 2), values (B, L), mask (B, L) bool."""
        h = self.mlp(torch.cat([self.fourier(coords, self.b_enc), vals[..., None]], dim=-1))
        m = mask[..., None].to(h.dtype)
        return self.head(self.norm((h * m).sum(1) / m.sum(1).clamp_min(1.0)))

    def quantize(self, z):
        zq, idx = self.fsq(z[None])
        return zq[0], idx[0].long()

    def codes(self, idx):
        return self.fsq.indices_to_codes(idx[None].long())[0]

    def decode(self, zq, coords):
        h = self.fourier(coords, self.b_dec)
        for lin, film in zip(self.layers, self.films):
            gamma, beta = film(zq).chunk(2, dim=-1)
            h = torch.sin(OMEGA0 * (lin(h) * (1.0 + gamma[:, None, :]) + beta[:, None, :]))
        return self.out(h)[..., 0]

    def forward(self, coords, vals, mask):
        zq, idx = self.quantize(self.encode(coords, vals, mask))
        return self.decode(zq, coords), idx


class Tessellation:
    """Padded per-patch arrays: flat indices (n, L), mask, unit-box coordinates (n, L, 2) and the patch grid."""

    def __init__(self, domain: Domain, patch: int, leaf: int) -> None:
        if domain.shape is not None:
            H, W = domain.shape
            leaves = [
                (np.arange(r, min(r + patch, H))[:, None] * W + np.arange(c, min(c + patch, W))[None, :]).reshape(-1)
                for r in range(0, H, patch) for c in range(0, W, patch)
            ]
            self.grid: tuple[int, ...] | None = patch_grid(domain.shape, patch)
        else:
            leaves = KdTree(domain.points(), leaf).leaves()
            self.grid = None
        pts = domain.points()
        n, L = len(leaves), max(len(lf) for lf in leaves)
        self.n, self.L = n, L
        self.idx = np.zeros((n, L), dtype=np.int64)
        self.mask = np.zeros((n, L), dtype=bool)
        self.coords = np.zeros((n, L, 2), dtype=np.float32)
        for i, lf in enumerate(leaves):
            m = len(lf)
            self.idx[i, :m] = lf
            self.mask[i, :m] = True
            sub = pts[lf]
            lo = sub.min(axis=0)
            ext = sub.max(axis=0) - lo
            self.coords[i, :m] = np.where(ext > 0, 2.0 * (sub - lo) / np.where(ext > 0, ext, 1.0) - 1.0, 0.0)
        self.counts = self.mask.sum(axis=1)

    def means(self, flat: np.ndarray) -> np.ndarray:
        return (flat[self.idx] * self.mask).sum(axis=1) / self.counts

    def deviations(self, flat: np.ndarray, mhat: np.ndarray, lo: float, hi: float) -> np.ndarray:
        """Scaled deviations of the patch values from ``mhat`` (n, L) float32, zero at padding."""
        return (((flat[self.idx] - mhat[:, None]) * (2.0 / span_of(lo, hi))) * self.mask).astype(np.float32)


@register
class SetFieldCodec(LearnedCodec):
    """The set-field tokenizer of the module docstring. Streams: ``symbols`` (one FSQ symbol per patch), ``side`` (the
    quantized patch means: Lorenzo differences over the patch grid on grids, first differences along the leaf order on
    meshes and point clouds), ``residual`` and ``escapes``.

    Parameters: ``patch`` (block side on grids and latitude-longitude grids, default 16; studied values 8, 16, 32),
    ``leaf`` (k-d leaf size on meshes and point clouds, default 256; studied values 64, 256, 1024), ``width`` of the
    encoder MLP (128) and ``siren_width`` (64). Runs on every 2D domain kind.
    """

    id = "set-field"
    residual_grid = True
    KINDS = ("grid", "latlon", "mesh2d", "pointcloud")
    default_batch = 128
    multi_domain = True

    def __init__(self, **params: Any) -> None:
        self._tess = DomainCache()  # at most 64 tessellations, least recently used out
        super().__init__(**params)

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        sha = cls._pop_state_sha(params)
        out: dict[str, Any] = {
            "patch": check_patch_param(params, "patch", 16, 4, 64),
            "leaf": check_patch_param(params, "leaf", 256, 16, 4096),
            "width": check_patch_param(params, "width", 128, 8, 512),
            "siren_width": check_patch_param(params, "siren_width", 64, 8, 256),
            **pop_mode(params),
            **pop_precision(params),
        }
        if params:
            raise ValueError(f"unknown set-field parameters {sorted(params)}")
        if sha is not None:
            out["state_sha256"] = sha
        return out

    def _build_module(self) -> SetFieldNet:
        return SetFieldNet(self._params["width"], self._params["siren_width"])

    def _tessellation(self, domain: Domain) -> Tessellation:
        key = (domain.sha256(), self._params["patch"], self._params["leaf"])
        return self._tess.get(key, lambda: Tessellation(domain, self._params["patch"], self._params["leaf"]))

    # network passes -----------------------------------------------------------------------------------------------
    def _predict(self, tess: Tessellation, idx: np.ndarray, mhat: np.ndarray, module, domain: Domain) -> np.ndarray:
        """The prediction (float64, flat over the domain) from the symbols and the decoded patch means; the encoder and
        the decoder both go through this function."""
        out = np.zeros(domain.n_values)
        half = span_of(self._lo, self._hi) / 2.0
        for a in range(0, tess.n, CHUNK):
            sl = slice(a, a + CHUNK)
            with decode_context(module):
                zq = module.codes(module_input(torch.from_numpy(idx[sl]), module))
                coords = module_input(torch.from_numpy(tess.coords[sl]), module)
                y = module.decode(module_input(zq, module), coords).double().cpu().numpy()
            m = tess.mask[sl]
            out[tess.idx[sl][m]] = (y * half + mhat[sl, None])[m]
        return out

    def _mean_stream(self, tess: Tessellation, means: np.ndarray, eps: float) -> tuple[bytes, np.ndarray]:
        if tess.grid is not None:
            return encode_means(means, tess.grid, eps)
        q = dual_quantize(means, eps)
        return encode_ints(np.diff(q, prepend=0)), dequantize(q, eps)

    def _read_means(self, tess: Tessellation, data: bytes, eps: float) -> np.ndarray:
        if tess.grid is not None:
            return decode_means(data, tess.grid, eps)
        return dequantize(np.cumsum(decode_ints(data, tess.n), dtype=np.int64), eps)

    # codec --------------------------------------------------------------------------------------------------------
    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        module = self._need_module(domain)
        tess = self._tessellation(domain)
        flat = x.astype(np.float64).reshape(-1)
        mean_bytes, mhat = self._mean_stream(tess, tess.means(flat), eps)
        dev = tess.deviations(flat, mhat, self._lo, self._hi)
        idx = np.empty(tess.n, dtype=np.int64)
        for a in range(0, tess.n, CHUNK):
            sl = slice(a, a + CHUNK)
            with deterministic_cpu():
                z = module.encode(torch.from_numpy(tess.coords[sl]), torch.from_numpy(dev[sl]),
                                  torch.from_numpy(tess.mask[sl]))
                idx[sl] = module.quantize(z)[1].numpy()
        pred = self._predict(tess, idx, mhat, self._decoder(self._params), domain)
        res = code_residual(flat, pred, eps, scan_layout(domain), self.residual_mode)
        return [
            StreamSpec("symbols", "symbols", "ans-static", tess.n, encode_ints(idx)),
            StreamSpec("side", "side", "ans-static", tess.n, mean_bytes),
            *res,
        ]

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        pred = self._prediction(streams, domain, eps, params)
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return decode_residual(pred.reshape(want), streams, eps, scan_layout(domain)).astype(dtype)

    def _prediction(self, streams, domain: Domain, eps: float, params) -> np.ndarray:
        module = self._need_module(domain, params)
        for name in ("symbols", "side", "residual"):
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
        tess = self._tessellation(domain)
        idx = decode_ints(streams["symbols"], tess.n)
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= module.fsq.codebook_size):
            raise ValueError("the symbols stream holds a symbol outside the codebook")
        mhat = self._read_means(tess, streams["side"], eps)
        return self._predict(tess, idx, mhat, self._decoder(params), domain)

    # training -----------------------------------------------------------------------------------------------------
    def _scale_range(self, fields, domain, lo, hi):
        """(-s, s) with s the RMS of the patch deviations of the training fields (the module docstring), accumulated
        in float64 one field at a time."""
        total, count = 0.0, 0
        for i, a in enumerate(fields):
            tess = self._tessellation(domain if isinstance(domain, Domain) else domain[i])
            vals = np.asarray(a, dtype=np.float64).reshape(-1)[tess.idx]
            dev = vals - ((vals * tess.mask).sum(axis=1) / tess.counts)[:, None]
            # a constant patch has no deviation: its computed mean can differ from the value by rounding
            dev[((vals == vals[:, :1]) | ~tess.mask).all(axis=1)] = 0.0
            total += float(np.square(dev[tess.mask]).sum())
            count += int(tess.counts.sum())
        s = math.sqrt(total / count)
        s = s if s > 0.0 else 1.0
        return -s, s

    def _prepare(self, fields, domain, lo, hi, val_domains=None):
        """One domain: its tessellation. One per field: every distinct training and validation domain's tessellation is
        built here, once, before the timed steps (``fit`` raised the cache to hold them all)."""
        self._prebuild(domain, val_domains)
        if isinstance(domain, Domain):
            return self._tessellation(domain)
        return None

    def _prebuild(self, domain, val_domains) -> None:
        for d in distinct_domains(domain, val_domains):
            self._tessellation(d)

    def _train_batch(self, tess, fields, domain, rng, batch, lo, hi):
        if not isinstance(domain, Domain):
            return self._train_batch_per_field(fields, domain, rng, batch, lo, hi)
        ks = rng.integers(len(fields), size=batch)
        ps = rng.integers(tess.n, size=batch)
        vals = np.empty((batch, tess.L))
        for i, (k, p) in enumerate(zip(ks, ps)):
            row = np.asarray(fields[k], dtype=np.float64).reshape(-1)[tess.idx[p]]
            if not np.isfinite(row[tess.mask[p]]).all():
                raise ValueError(f"training field {int(k)} has non-finite values")
            vals[i] = row
        mask = tess.mask[ps]
        mean = (vals * mask).sum(axis=1) / tess.counts[ps]
        dev = ((vals - mean[:, None]) * (2.0 / span_of(lo, hi)) * mask).astype(np.float32)
        return torch.from_numpy(tess.coords[ps]), torch.from_numpy(dev), torch.from_numpy(mask)

    def _train_batch_per_field(self, fields, domains, rng, batch, lo, hi):
        """(field, patch) pairs over all fields, each patch from its own field's domain; the rows are padded to the
        largest leaf of the batch with the mask false."""
        ks = rng.integers(len(fields), size=batch)
        rows = []
        for k in ks:
            tess = self._tessellation(domains[int(k)])
            p = int(rng.integers(tess.n))
            m = int(tess.counts[p])
            row = np.asarray(fields[int(k)], dtype=np.float64).reshape(-1)[tess.idx[p, :m]]
            if not np.isfinite(row).all():
                raise ValueError(f"training field {int(k)} has non-finite values")
            rows.append((row, tess.coords[p, :m]))
        length = max(r[0].size for r in rows)
        vals = np.zeros((batch, length))
        coords = np.zeros((batch, length, 2), dtype=np.float32)
        mask = np.zeros((batch, length), dtype=bool)
        for i, (row, c) in enumerate(rows):
            vals[i, : row.size], coords[i, : row.size], mask[i, : row.size] = row, c, True
        mean = (vals * mask).sum(axis=1) / mask.sum(axis=1)
        dev = ((vals - mean[:, None]) * (2.0 / span_of(lo, hi)) * mask).astype(np.float32)
        return torch.from_numpy(coords), torch.from_numpy(dev), torch.from_numpy(mask)

    def _train_loss(self, module, batch):
        coords, dev, mask = batch
        y, _ = module(coords, dev, mask)
        m = mask.to(y.dtype)
        return (((y - dev) ** 2) * m).sum() / m.sum()

    def _validate(self, module, tess, fields, domain, lo, hi, device):
        """Relative L2 over whole fields (each on its own domain), and the same for the patch means alone."""
        errs, errs_mean = [], []
        half = span_of(lo, hi) / 2.0
        with torch.no_grad():
            for i, a in enumerate(fields):
                tess = self._tessellation(domain if isinstance(domain, Domain) else domain[i])
                flat = np.asarray(a, dtype=np.float64).reshape(-1)
                means = tess.means(flat)
                dev = tess.deviations(flat, means, lo, hi)
                pred = np.zeros(flat.size)
                for s in range(0, tess.n, CHUNK):
                    sl = slice(s, s + CHUNK)
                    y, _ = module(torch.from_numpy(tess.coords[sl]).to(device), torch.from_numpy(dev[sl]).to(device),
                                  torch.from_numpy(tess.mask[sl]).to(device))
                    m = tess.mask[sl]
                    pred[tess.idx[sl][m]] = (y.double().cpu().numpy() * half + means[sl, None])[m]
                errs.append(relative_l2(pred, flat))
                by_mean = np.zeros(flat.size)
                by_mean[tess.idx[tess.mask]] = np.broadcast_to(means[:, None], tess.idx.shape)[tess.mask]
                errs_mean.append(relative_l2(by_mean, flat))
        return {"rel_l2": float(np.mean(errs)), "rel_l2_mean": float(np.mean(errs_mean))}
