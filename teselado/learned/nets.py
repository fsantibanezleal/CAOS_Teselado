"""Networks shared by the learned tokenizers: the deterministic CPU context, domain-aware padding, the range scaling,
residual convolution blocks, the grid autoencoder and the quantizer adapter over ``vector_quantize_pytorch``."""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from vector_quantize_pytorch import FSQ, ResidualFSQ, VectorQuantize

LEVELS = (8, 5, 5, 5)


# determinism --------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def deterministic_cpu():
    """Run a block without gradients, with deterministic algorithms and one intra-op thread; both are restored.

    Every forward pass inside ``encode`` and ``decode`` runs in this context on CPU in float32, so the prediction the
    encoder uses is the one the decoder rebuilds on the same machine and library versions. Another machine may differ
    by rounding: the verify-and-escape step of the base class covers only the encoding machine.
    """
    prev = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(prev, warn_only=warn)


# padding and scaling ------------------------------------------------------------------------------------------------
def pad_field(a: np.ndarray, kind: str, mult: int) -> np.ndarray:
    """Pad a 2D array at the high edges to a multiple of ``mult``: reflection on grids; on latitude-longitude grids
    circular in longitude (axis 1) and replicated in latitude (axis 0)."""
    ph, pw = -a.shape[0] % mult, -a.shape[1] % mult
    if not ph and not pw:
        return a
    if kind == "latlon":
        out = np.pad(a, ((0, 0), (0, pw)), mode="wrap") if pw else a
        return np.pad(out, ((0, ph), (0, 0)), mode="edge") if ph else out
    return np.pad(a, ((0, ph), (0, pw)), mode="reflect")


def span_of(lo: float, hi: float) -> float:
    return float(hi) - float(lo) if float(hi) > float(lo) else 1.0


def scale_in(x, lo: float, hi: float) -> np.ndarray:
    """x_s = 2 (x - lo) / (hi - lo) - 1 in float64, then float32."""
    return (2.0 * (np.asarray(x, dtype=np.float64) - float(lo)) / span_of(lo, hi) - 1.0).astype(np.float32)


def scale_out(y, lo: float, hi: float) -> np.ndarray:
    """p = lo + (y_s + 1) (hi - lo) / 2 in float64."""
    return float(lo) + (np.asarray(y, dtype=np.float64) + 1.0) * span_of(lo, hi) / 2.0


# grid networks ------------------------------------------------------------------------------------------------------
def groups(c: int) -> int:
    """GroupNorm groups: 8 from width 64 up, fewer below, so every group keeps at least 8 channels and the norm does
    not erase the per-channel offset a one-channel group would."""
    return max(1, min(8, c // 8))


class ResBlock(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        g = groups(c)
        self.n1, self.c1 = nn.GroupNorm(g, c), nn.Conv2d(c, c, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(g, c), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        return x + self.c2(F.silu(self.n2(h)))


class Quantizer(nn.Module):
    """One interface over the three quantizers: ``forward(z)`` gives (quantized, indices (b, h, w, Q), loss) and
    ``from_indices(idx, nq)`` the dequantized latent from the first ``nq`` of the Q index planes."""

    def __init__(self, kind: str, dim: int, codebook_size: int = 512, levels=LEVELS, num_quantizers: int = 4) -> None:
        super().__init__()
        self.kind = kind
        self.n_q = 1
        if kind == "vqvae":
            self.q = VectorQuantize(
                dim=dim, codebook_size=codebook_size, decay=0.99, kmeans_init=True, kmeans_iters=10,
                threshold_ema_dead_code=2, commitment_weight=0.25, accept_image_fmap=True,
                straight_through=True, rotation_trick=False,
            )
        elif kind == "fsq":
            self.q = FSQ(levels=list(levels), dim=dim)
        elif kind == "rfsq":
            self.n_q = int(num_quantizers)
            self.q = ResidualFSQ(levels=list(levels), num_quantizers=self.n_q, dim=dim, quantize_dropout=True)
        else:
            raise ValueError(f"unknown quantizer {kind!r}")
        self.codebook_size = int(self.q.codebook_size)

    def forward(self, z):
        b, d, h, w = z.shape
        if self.kind == "vqvae":
            zq, idx, loss = self.q(z)
            return zq, idx.reshape(b, h, w, 1).long(), loss.mean()
        flat = z.permute(0, 2, 3, 1).reshape(b, h * w, d)
        zq, idx = self.q(flat)
        zq = zq.reshape(b, h, w, d).permute(0, 3, 1, 2)
        return zq, idx.reshape(b, h, w, -1).long(), z.new_zeros(())

    def from_indices(self, idx, nq: int):
        b, h, w, _ = idx.shape
        if self.kind == "vqvae":
            return self.q.get_output_from_indices(idx[..., 0])
        if self.kind == "fsq":
            codes = self.q.indices_to_codes(idx[..., 0].reshape(b, h * w))
        else:
            masked = idx.clone().reshape(b, h * w, self.n_q)
            masked[..., nq:] = -1
            codes = self.q.get_output_from_indices(masked)
        return codes.reshape(b, h, w, -1).permute(0, 3, 1, 2)


class GridAutoencoder(nn.Module):
    """Convolutional encoder of residual blocks (GroupNorm, SiLU) with ``downsample`` in {4, 8} by strided
    convolutions, a quantizer, and the mirrored decoder (nearest upsampling and convolutions)."""

    def __init__(self, kind: str, downsample: int = 8, width: int = 64, latent_dim: int = 32, **qkw) -> None:
        super().__init__()
        c, stages = width, int(math.log2(downsample))
        enc: list[nn.Module] = [nn.Conv2d(1, c, 3, padding=1), ResBlock(c)]
        dec: list[nn.Module] = [nn.Conv2d(latent_dim, c, 3, padding=1), ResBlock(c)]
        for _ in range(stages):
            enc += [nn.Conv2d(c, c, 3, stride=2, padding=1), ResBlock(c)]
            dec += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1), ResBlock(c)]
        enc += [nn.GroupNorm(groups(c), c), nn.SiLU(), nn.Conv2d(c, latent_dim, 1)]
        dec += [nn.GroupNorm(groups(c), c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1)]
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)
        self.quant = Quantizer(kind, latent_dim, **qkw)
        self.downsample = downsample

    def forward(self, x):
        zq, idx, loss = self.quant(self.enc(x))
        return self.dec(zq), loss, idx

    def encode_indices(self, x):
        return self.quant(self.enc(x))[1]

    def decode_indices(self, idx, nq: int):
        return self.dec(self.quant.from_indices(idx, nq))
