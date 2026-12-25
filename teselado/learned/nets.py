"""Networks shared by the learned tokenizers: the deterministic CPU context, domain-aware padding, the range scaling,
residual convolution blocks, the grid autoencoder and the quantizer adapter over ``vector_quantize_pytorch``."""
from __future__ import annotations

import contextlib
import copy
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

    Every forward pass inside ``encode`` and ``decode`` on the CPU runs in this context. The encoder's passes are in
    float32 and only choose symbols, which are transmitted. The passes from the symbols to the prediction run in the
    precision the description names: float64 (:func:`float64_copy`), whose rounding on another processor stays far
    below the decoder tolerance, or float32 (descriptions of earlier releases and ``decoder_precision="single"``),
    where another processor may differ by more than that tolerance.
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


def _to_double(module, args):
    return tuple(a.double() if torch.is_tensor(a) and a.is_floating_point() else a for a in args)


def float64_copy(module: nn.Module) -> nn.Module:
    """A copy of ``module`` in float64 that brings the floating inputs of every layer with parameters to float64 before
    the layer (dequantized codes are float32 as the library makes them); the module itself stays in float32."""
    out = copy.deepcopy(module).double().eval()
    for layer in out.modules():
        if next(layer.parameters(recurse=False), None) is not None:
            layer.register_forward_pre_hook(_to_double)
    return out


def module_input(t: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """``t`` on the device of ``module``, and in its precision when it is a floating tensor."""
    p = next(module.parameters())
    return t.to(p.device, p.dtype if t.is_floating_point() else t.dtype)


def decode_context(module: nn.Module):
    """:func:`deterministic_cpu` for a network on the CPU. On a graphics card only gradients are off: its rounding in
    float64 is far below every tolerance used, and no global torch setting is changed."""
    return deterministic_cpu() if next(module.parameters()).device.type == "cpu" else torch.no_grad()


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
                dead_code_threshold_ratio=2 / codebook_size, commitment_weight=0.25, accept_image_fmap=True,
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


# set networks ------------------------------------------------------------------------------------------------------
N_FREQ = 16
SIGMA = 3.0
OMEGA0 = 30.0


def fourier_features(c: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[sin(2 pi c B^T), cos(2 pi c B^T)] for coordinates c (..., 2) and frequencies B (n_freq, 2)."""
    a = 2.0 * math.pi * (c @ b.t())
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


def _gaussian(n: int, seed: int | None) -> torch.Tensor:
    if seed is None:
        return torch.randn(n, 2) * SIGMA
    g = torch.Generator().manual_seed(int(seed))
    return torch.randn(n, 2, generator=g) * SIGMA


class SetEncoder(nn.Module):
    """The set encoder of the set-field tokenizer: Fourier features of the coordinates concatenated with the value, a
    3-layer MLP, masked mean pooling and a layer norm, then a linear head to ``out_dim``.

    ``scale_dim`` extra inputs (the patch scale of the tessellation codec) are concatenated to the pooled vector before
    the head; at ``scale_dim = 0`` the module is the set-field encoder. ``seed`` fixes the Gaussian frequencies
    (``None`` draws them from the global generator, as the set-field network does).
    """

    def __init__(self, width: int = 128, out_dim: int = 6, scale_dim: int = 0, seed: int | None = None) -> None:
        super().__init__()
        self.register_buffer("b_enc", _gaussian(N_FREQ, seed))
        self.mlp = nn.Sequential(
            nn.Linear(2 * N_FREQ + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.norm = nn.LayerNorm(width)  # keeps z spread over the quantizer range from the first step
        self.head = nn.Linear(width + scale_dim, out_dim)

    def forward(self, coords, vals, mask, scale=None):
        """z (B, out_dim) from coords (B, L, 2), values (B, L), mask (B, L) bool and scale (B, scale_dim)."""
        h = self.mlp(torch.cat([fourier_features(coords, self.b_enc), vals[..., None]], dim=-1))
        m = mask[..., None].to(h.dtype)
        pooled = self.norm((h * m).sum(1) / m.sum(1).clamp_min(1.0))
        if scale is not None:
            pooled = torch.cat([pooled, scale.to(pooled.dtype)], dim=-1)
        return self.head(pooled)


class FilmSiren(nn.Module):
    """The decoder of the set-field tokenizer: a 3-layer SIREN (omega_0 = 30, SIREN initialisation) on the Fourier
    features of the coordinate, each layer modulated by a linear map of the conditioning vector (FiLM).

    ``cond_dim`` is the width of the conditioning vector (6 in the set-field tokenizer; 6 plus the patch scale in the
    tessellation codec).
    """

    def __init__(self, siren_width: int = 64, cond_dim: int = 6, seed: int | None = None) -> None:
        super().__init__()
        self.register_buffer("b_dec", _gaussian(N_FREQ, seed))
        self.layers = nn.ModuleList(
            [nn.Linear(2 * N_FREQ, siren_width), nn.Linear(siren_width, siren_width),
             nn.Linear(siren_width, siren_width)]
        )
        self.films = nn.ModuleList([nn.Linear(cond_dim, 2 * siren_width) for _ in range(3)])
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

    def forward(self, cond, coords):
        """The decoded value (B, L) at coords (B, L, 2) under the conditioning cond (B, cond_dim)."""
        h = fourier_features(coords, self.b_dec)
        for lin, film in zip(self.layers, self.films):
            gamma, beta = film(cond).chunk(2, dim=-1)
            h = torch.sin(OMEGA0 * (lin(h) * (1.0 + gamma[:, None, :]) + beta[:, None, :]))
        return self.out(h)[..., 0]
