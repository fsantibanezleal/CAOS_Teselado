"""Error, spectral and region-integral metrics; all arithmetic in float64."""
from __future__ import annotations

import numpy as np


def _pair(x, y) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} and {b.shape}")
    return a, b


def max_abs_error(x, y) -> float:
    a, b = _pair(x, y)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def max_err_over_eps(x, y, eps: float) -> float:
    """The largest pointwise error as a multiple of eps (at most 1.0 when the bound holds)."""
    if not eps > 0:
        raise ValueError("eps must be positive")
    return max_abs_error(x, y) / float(eps)


def rel_l2(x, y, weights=None) -> float:
    """Weighted relative L2 error ``sqrt(sum w (x-y)^2) / sqrt(sum w x^2)``.

    0 for two zero fields, inf for a zero reference with a non-zero error.
    """
    a, b = _pair(x, y)
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != a.shape:
        raise ValueError(f"weights have shape {w.shape}, expected {a.shape}")
    num = float(np.sum(w * (a - b) ** 2))
    den = float(np.sum(w * a**2))
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return float(np.sqrt(num / den))


def psnr(x, y, value_range) -> float:
    """Peak signal-to-noise ratio in dB; ``value_range`` is the span or a (low, high) pair; inf for identical fields."""
    a, b = _pair(x, y)
    span = float(value_range) if np.ndim(value_range) == 0 else float(value_range[1]) - float(value_range[0])
    if not span > 0:
        raise ValueError("value_range must be positive")
    mse = float(np.mean((a - b) ** 2)) if a.size else 0.0
    if mse == 0.0:
        return float("inf")
    return float(20.0 * np.log10(span) - 10.0 * np.log10(mse))


def radial_spectrum(field2d) -> tuple[np.ndarray, np.ndarray]:
    """Power spectrum of the mean-removed 2D field, summed over integer radial wavenumber bins.

    Returns ``(k, power)`` with ``k = 0..kmax``; the powers sum to the mean square of the mean-removed field (Parseval).
    """
    f = np.asarray(field2d, dtype=np.float64)
    if f.ndim != 2:
        raise ValueError(f"radial_spectrum needs a 2D field, got {f.ndim}D")
    f = f - f.mean()
    p = np.abs(np.fft.fft2(f)) ** 2 / float(f.size) ** 2
    ky = np.fft.fftfreq(f.shape[0]) * f.shape[0]
    kx = np.fft.fftfreq(f.shape[1]) * f.shape[1]
    kr = np.rint(np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)).astype(np.int64)
    power = np.bincount(kr.reshape(-1), weights=p.reshape(-1))
    return np.arange(power.size), power


def log_spectral_distance(a, b) -> float:
    """Root-mean-square difference of two power spectra in dB, ``sqrt(mean((10 log10(a/b))^2))``."""
    pa, pb = _pair(a, b)
    if pa.ndim != 1:
        raise ValueError("spectra must be 1D")
    tiny = 1e-300
    d = 10.0 * (np.log10(np.maximum(pa, tiny)) - np.log10(np.maximum(pb, tiny)))
    return float(np.sqrt(np.mean(d**2))) if d.size else 0.0


def region_integrals(values, weights, labels, n_regions: int) -> np.ndarray:
    """Weighted sum of the values per region label (``numpy.bincount``), shape (n_regions,)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    lab = np.asarray(labels).reshape(-1)
    if not (v.size == w.size == lab.size):
        raise ValueError("values, weights and labels must have the same length")
    if lab.size and (lab.min() < 0 or lab.max() >= n_regions):
        raise ValueError(f"labels must lie in [0, {n_regions})")
    return np.bincount(lab.astype(np.int64), weights=v * w, minlength=int(n_regions))


def integral_error_over_tau(x, y, weights, labels, n_regions: int, tau: float) -> float:
    """Largest absolute difference of the region integrals divided by tau (at most 1.0 when conservation holds)."""
    if not tau > 0:
        raise ValueError("tau must be positive")
    ix = region_integrals(x, weights, labels, n_regions)
    iy = region_integrals(y, weights, labels, n_regions)
    return float(np.max(np.abs(ix - iy))) / float(tau)
