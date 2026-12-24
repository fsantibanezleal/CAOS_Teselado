"""Shared builders and checks for the certified-recovery tests."""
from __future__ import annotations

import numpy as np

from teselado.certify import regions_for
from teselado.domain import Domain


def power_law_field(n: int, slope: float, seed: int = 7) -> np.ndarray:
    """A square 2D field with a radial power spectrum of slope ``-slope``, scaled to [0, 1]."""
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n)[:, None]
    ky = np.fft.fftfreq(n)[None, :]
    k = np.sqrt(kx**2 + ky**2)
    k[0, 0] = 1.0
    amp = k ** (-(slope + 1.0) / 2.0)
    amp[0, 0] = 0.0
    u = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
    return (u - u.min()) / (u.max() - u.min())


def region_weights(domain: Domain, kind="blocks", block=8, labels=None):
    """(labels, R, weights, W_k) of a domain's regions."""
    lab, n_regions = regions_for(domain, kind, block, labels)
    w = domain.weights()
    return lab, n_regions, w, np.bincount(lab, weights=w, minlength=n_regions)


def integral_errors(x, y, domain: Domain, labels, n_regions: int) -> np.ndarray:
    """|integral of y - integral of x| per region, in float64."""
    w = domain.weights()
    dx = np.asarray(x, dtype=np.float64).reshape(-1)
    dy = np.asarray(y, dtype=np.float64).reshape(-1)
    return np.abs(np.bincount(labels, weights=w * (dy - dx), minlength=n_regions))


def mesh_domain(n: int = 17, seed: int = 3) -> Domain:
    """A jittered unit-square triangle mesh with n x n nodes."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1) + 0.01 * rng.standard_normal((n * n, 2))
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.stack([a, b, c], axis=1), np.stack([b, d, c], axis=1)])
    return Domain.mesh2d(pts, tris)


def assert_both(x, y, domain: Domain, eps: float, tau: float, *, block: int = 8, labels=None) -> None:
    """The two guarantees of a conserving codec: every value within eps and every region integral within tau."""
    kind = "given" if labels is not None else "blocks"
    lab, n_regions = regions_for(domain, kind, block, labels)
    assert np.asarray(y).dtype == np.asarray(x).dtype
    assert np.abs(np.asarray(y, dtype=np.float64) - np.asarray(x, dtype=np.float64)).max() <= eps
    assert integral_errors(x, y, domain, lab, n_regions).max() <= tau
