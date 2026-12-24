"""Shared fixtures and helpers for the teselado tests."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def smooth_field(shape, rng, noise=0.01, dtype="float64"):
    """A smooth multi-scale field plus white noise, in the requested shape and dtype."""
    axes = [np.linspace(0.0, 1.0, n) for n in shape]
    grids = np.meshgrid(*axes, indexing="ij")
    f = np.zeros(shape)
    for k, g in enumerate(grids):
        f += np.sin(2.0 * np.pi * (k + 1.5) * g) + 0.5 * np.cos(7.0 * g + k)
    f += noise * rng.standard_normal(shape)
    return f.astype(dtype)


def resealed(header, streams):
    """A description of a header altered on purpose, sealed again, so the check the test names is reached."""
    from teselado.description import Description, seal

    return Description(seal(header), list(streams))
