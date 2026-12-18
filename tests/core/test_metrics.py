import numpy as np
import pytest

from teselado.metrics import (
    integral_error_over_tau,
    log_spectral_distance,
    max_abs_error,
    max_err_over_eps,
    psnr,
    radial_spectrum,
    region_integrals,
    rel_l2,
)


def test_max_errors():
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y = np.array([1.5, 2.0, 2.0], dtype=np.float32)
    assert max_abs_error(x, y) == 1.0
    assert max_err_over_eps(x, y, 2.0) == 0.5
    assert max_abs_error(np.array([]), np.array([])) == 0.0
    with pytest.raises(ValueError):
        max_abs_error(x, y[:2])


def test_rel_l2_weighted_and_unweighted():
    x = np.array([3.0, 4.0])
    y = np.array([3.0, 0.0])
    assert np.isclose(rel_l2(x, y), 4.0 / 5.0)
    w = np.array([1.0, 4.0])
    assert np.isclose(rel_l2(x, y, w), np.sqrt(4 * 16) / np.sqrt(9 + 4 * 16))
    assert rel_l2(np.zeros(3), np.zeros(3)) == 0.0
    assert rel_l2(np.zeros(3), np.ones(3)) == np.inf


def test_psnr():
    x = np.zeros(4)
    y = np.array([0.1, 0.1, 0.1, 0.1])
    assert np.isclose(psnr(x, y, 1.0), 20.0)
    assert np.isclose(psnr(x, y, (0.0, 2.0)), 20.0 + 20 * np.log10(2.0))
    assert psnr(x, x, 1.0) == np.inf


def test_radial_spectrum_single_sinusoid_parseval():
    n = 64
    i, j = np.indices((n, n))
    f = 3.0 + 2.0 * np.cos(2 * np.pi * 5 * i / n)
    k, p = radial_spectrum(f)
    assert k[0] == 0 and np.array_equal(k, np.arange(k.size))
    g = f - f.mean()
    assert np.isclose(p.sum(), np.mean(g**2))  # Parseval, mean removed
    assert np.isclose(p[5] / p.sum(), 1.0) and p[5] > 1.0
    assert p[0] < 1e-20
    mask = np.ones(p.size, dtype=bool)
    mask[5] = False
    assert p[mask].max() < 1e-20
    with pytest.raises(ValueError):
        radial_spectrum(np.zeros(8))


def test_log_spectral_distance():
    a = np.array([1.0, 10.0])
    b = np.array([1.0, 1.0])
    assert np.isclose(log_spectral_distance(a, b), np.sqrt((0 + 100.0) / 2))
    assert log_spectral_distance(a, a) == 0.0
    with pytest.raises(ValueError):
        log_spectral_distance(a, b[:1])


def test_region_integrals_and_error_over_tau():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    w = np.array([1.0, 1.0, 2.0, 0.5])
    lab = np.array([0, 0, 1, 1])
    assert np.allclose(region_integrals(v, w, lab, 3), [3.0, 8.0, 0.0])
    y = v + np.array([0.0, 0.1, 0.0, -0.4])
    # region 0: 0.1; region 1: -0.2 -> max 0.2
    assert np.isclose(integral_error_over_tau(v, y, w, lab, 3, 0.1), 2.0)
    with pytest.raises(ValueError):
        integral_error_over_tau(v, y, w, lab, 3, 0.0)
    with pytest.raises(ValueError):
        region_integrals(v, w, np.array([0, 0, 5, 1]), 3)
