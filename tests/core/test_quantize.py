import numpy as np
import pytest

from teselado.quantize import dequantize, dual_quantize, lloyd, verify_bound


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("rel", [1e-2, 1e-4, 1e-6])
def test_bound_holds_on_a_million_values(dtype, rel):
    rng = np.random.default_rng(7)
    x = (rng.standard_normal(10**6) * 3.0).astype(dtype)
    eps = rel * float(x.max() - x.min())
    q = dual_quantize(x, eps)
    assert q.dtype == np.int64
    xh = dequantize(q, eps)
    assert xh.dtype == np.float64
    # in float64 arithmetic, the pure dual quantization error is at most eps (float64 rounding aside)
    assert np.abs(xh - x.astype(np.float64)).max() <= eps * (1 + 1e-9)
    xh_cast = xh.astype(dtype)
    bad = verify_bound(x, xh_cast, eps)
    assert bad.dtype.kind == "i"
    assert np.abs(xh_cast.astype(np.float64)[np.setdiff1d(np.arange(x.size), bad)] - x[np.setdiff1d(np.arange(x.size), bad)]).max() <= eps


def test_verify_bound_flags_violations_nan_and_inf():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.05, 1.2, np.nan, np.inf])
    assert verify_bound(x, y, 0.1).tolist() == [1, 2, 3]
    assert verify_bound(x, x, 1e-300).size == 0


def test_overflow_and_bad_eps():
    with pytest.raises(ValueError, match="2\\*\\*52"):
        dual_quantize(np.array([1e10]), 1e-7)
    with pytest.raises(ValueError):
        dual_quantize(np.array([1.0]), 0.0)
    with pytest.raises(ValueError):
        dual_quantize(np.array([1.0]), -1.0)
    with pytest.raises(ValueError):
        dual_quantize(np.array([1.0]), float("nan"))
    assert dual_quantize(np.array([]), 1.0).size == 0


def test_dual_quantize_ties_and_signs():
    q = dual_quantize(np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]), 0.5)
    assert q.tolist() == [-1, 0, 0, 0, 1, 2]


def test_lloyd_finds_two_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=-5.0, scale=0.3, size=(500, 2))
    b = rng.normal(loc=5.0, scale=0.3, size=(500, 2))
    v = np.vstack([a, b])
    cb, asg, dist = lloyd(v, 2, iters=30, seed=0)
    assert cb.shape == (2, 2) and asg.shape == (1000,)
    centers = cb[np.argsort(cb[:, 0])]
    assert np.allclose(centers, [[-5, -5], [5, 5]], atol=0.1)
    assert len(set(asg[:500].tolist())) == 1 and len(set(asg[500:].tolist())) == 1
    assert asg[0] != asg[500]
    assert 0.0 < dist < 0.5
    # distortion does not increase with more iterations, deterministic for a seed
    ds = [lloyd(v, 2, iters=n, seed=0)[2] for n in (1, 2, 5, 30)]
    assert all(b <= a + 1e-12 for a, b in zip(ds, ds[1:]))
    cb2, asg2, dist2 = lloyd(v, 2, iters=30, seed=0)
    assert np.array_equal(cb, cb2) and np.array_equal(asg, asg2) and dist == dist2


def test_lloyd_power_of_two_and_k1_and_errors():
    v = np.random.default_rng(1).random((300, 4))
    cb, asg, dist = lloyd(v, 1)
    assert np.allclose(cb[0], v.mean(axis=0))
    assert np.isclose(dist, ((v - v.mean(axis=0)) ** 2).sum(axis=1).mean())
    d = [lloyd(v, k, iters=10)[2] for k in (1, 2, 4, 8, 16)]
    assert all(b < a for a, b in zip(d, d[1:]))
    with pytest.raises(ValueError):
        lloyd(v, 3)
    with pytest.raises(ValueError):
        lloyd(v[:2], 4)


def test_lloyd_reseeds_empty_cells():
    v = np.vstack([np.zeros((50, 2)), np.ones((50, 2)) * 3.0])
    cb, asg, dist = lloyd(v, 4, iters=5, seed=1)
    assert cb.shape == (4, 2) and np.isfinite(cb).all()
    assert dist < 1e-6
