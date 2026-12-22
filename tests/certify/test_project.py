"""The projection of the certified recovery: exact K = 1 solve, semismooth Newton for K = 3, edge cases."""
from __future__ import annotations

import numpy as np
import pytest

from teselado.certify import feasible, project


def _bisect_reference(v0, w, labels, R, r, box):
    """Per-region bisection on lambda: sum w clip(lambda, -b, b) = r."""
    lam = np.zeros(R)
    for k in range(R):
        m = labels == k
        lo, hi = -float(box[m].max()), float(box[m].max())
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if np.sum(w[m] * np.clip(mid, -box[m], box[m])) < r[k]:
                lo = mid
            else:
                hi = mid
        lam[k] = 0.5 * (lo + hi)
    return lam


def test_k1_matches_bisection_and_hits_the_target(rng):
    n, R = 600, 12
    labels = rng.integers(0, R, n)
    labels[:R] = np.arange(R)
    w = rng.uniform(0.5, 2.0, n)
    box = np.where(rng.random(n) < 0.2, 0.0, rng.uniform(0.01, 0.1, n))
    v0 = rng.normal(size=n)
    cap = np.bincount(labels, weights=w * box, minlength=R)
    r = rng.uniform(-0.8, 0.8, R) * cap
    targets = (np.bincount(labels, weights=w * v0, minlength=R) + r)[:, None]
    v, lam, it = project(v0, w, labels, R, targets, box)
    assert lam.shape == (R, 1) and isinstance(it, int)
    got = np.bincount(labels, weights=w * v, minlength=R)
    assert np.allclose(got, targets[:, 0], rtol=0, atol=1e-12)
    assert np.all(np.abs(v - v0) <= box + 1e-15)
    ref = _bisect_reference(v0, w, labels, R, r, box)
    assert np.allclose(lam[:, 0], ref, atol=1e-12)
    assert np.all(feasible(v0, w, labels, R, targets, box, 0.0))


def test_infeasible_region_saturates_at_the_box_edge(rng):
    labels = np.zeros(10, dtype=np.int64)
    w = np.ones(10)
    box = np.full(10, 0.1)
    v0 = np.zeros(10)
    targets = np.array([[5.0]])
    v, _, _ = project(v0, w, labels, 1, targets, box)
    assert np.allclose(v, 0.1)
    assert not feasible(v0, w, labels, 1, targets, box, 0.0)[0]
    v, _, _ = project(v0, w, labels, 1, -targets, box)
    assert np.allclose(v, -0.1)


def test_edge_regions(rng):
    # single region, constant field
    n = 50
    v0 = np.full(n, 3.0)
    v, lam, _ = project(v0, np.ones(n), np.zeros(n, dtype=np.int64), 1, np.array([[150.0 + 0.5]]), np.full(n, 0.1))
    assert np.isclose(v.sum(), 150.5, atol=1e-12) and np.allclose(v, 3.01)
    # R = n: every region has one value, the projection moves it by its own residual inside the box
    labels = np.arange(n)
    w = np.full(n, 2.0)
    targets = (2.0 * v0 + 0.1)[:, None]
    v, _, _ = project(v0, w, labels, n, targets, np.full(n, 0.2))
    assert np.allclose(v, v0 + 0.05, atol=1e-13)
    # every value of the region is exact: the projection is the identity
    v, _, _ = project(v0, w, labels, n, targets, np.zeros(n))
    assert np.array_equal(v, v0)


def test_k1_is_independent_of_the_region_numbering(rng):
    n, R = 400, 9
    labels = rng.integers(0, R, n)
    labels[:R] = np.arange(R)
    w = rng.uniform(0.5, 2.0, n)
    box = rng.uniform(0.01, 0.1, n)
    v0 = rng.normal(size=n)
    r = rng.uniform(-0.5, 0.5, R) * np.bincount(labels, weights=w * box, minlength=R)
    targets = np.bincount(labels, weights=w * v0, minlength=R) + r
    v1, _, _ = project(v0, w, labels, R, targets[:, None], box)
    perm = rng.permutation(R)
    v2, _, _ = project(v0, w, perm[labels], R, targets[np.argsort(perm)][:, None], box)
    assert np.allclose(v1, v2, rtol=0, atol=1e-13)


def _k3_problem(rng, n=200, R=4, scale=0.05):
    labels = np.sort(rng.integers(0, R, n))
    labels[:R] = np.arange(R)
    labels = np.sort(labels)
    coords = rng.uniform(0, 10, (n, 2))
    w = rng.uniform(0.5, 2.0, n)
    box = np.full(n, scale)
    v0 = rng.normal(size=n)
    return labels, R, coords, w, box, v0


def _phi(coords, w, labels, R):
    W = np.bincount(labels, weights=w, minlength=R)
    xb = np.bincount(labels, weights=w * coords[:, 0], minlength=R) / W
    yb = np.bincount(labels, weights=w * coords[:, 1], minlength=R) / W
    return np.stack([np.ones(len(w)), coords[:, 0] - xb[labels], coords[:, 1] - yb[labels]], axis=1)


def test_k3_hits_the_three_functionals_inside_the_box(rng):
    labels, R, coords, w, box, v0 = _k3_problem(rng)
    phi = _phi(coords, w, labels, R)
    # a reachable target: shift the field by a feasible point of the box
    dv = box * np.sin(coords[:, 0]) * 0.5
    targets = np.stack([np.bincount(labels, weights=w * phi[:, j] * (v0 + dv), minlength=R) for j in range(3)], 1)
    v, lam, it = project(v0, w, labels, R, targets, box, functionals=3, coords=coords)
    got = np.stack([np.bincount(labels, weights=w * phi[:, j] * v, minlength=R) for j in range(3)], 1)
    assert np.allclose(got, targets, rtol=1e-9, atol=1e-9)
    assert np.all(np.abs(v - v0) <= box + 1e-15) and lam.shape == (R, 3) and 1 <= it <= 50
    assert np.all(feasible(v0, w, labels, R, targets, box, 0.0, functionals=3, coords=coords))


def test_k3_is_the_kkt_point_of_the_weighted_least_squares_problem(rng):
    scipy_opt = pytest.importorskip("scipy.optimize")
    n = 14
    labels = np.zeros(n, dtype=np.int64)
    coords = rng.uniform(0, 5, (n, 2))
    w = rng.uniform(0.5, 2.0, n)
    box = np.full(n, 0.08)
    v0 = rng.normal(size=n)
    phi = _phi(coords, w, labels, 1)
    dv = 0.05 * np.cos(3 * coords[:, 1])
    targets = (phi * (w * (v0 + dv))[:, None]).sum(axis=0)[None, :]
    v, _, _ = project(v0, w, labels, 1, targets, box, functionals=3, coords=coords)
    cons = {"type": "eq", "fun": lambda x: (phi * (w * (v0 + x))[:, None]).sum(axis=0) - targets[0]}
    sol = scipy_opt.minimize(
        lambda x: float(np.sum(w * x**2)), np.zeros(n), jac=lambda x: 2 * w * x, constraints=[cons],
        bounds=[(-b, b) for b in box], method="SLSQP", options={"ftol": 1e-14, "maxiter": 500},
    )
    assert sol.success
    assert np.allclose(v - v0, sol.x, atol=1e-6)


def test_k3_needs_two_coordinates_and_a_matching_shape(rng):
    with pytest.raises(ValueError):
        project(np.zeros(4), np.ones(4), np.zeros(4, dtype=np.int64), 1, np.zeros((1, 3)), np.ones(4), functionals=3)
    with pytest.raises(ValueError):
        project(np.zeros(4), np.ones(4), np.zeros(4, dtype=np.int64), 1, np.zeros((1, 2)), np.ones(4))
