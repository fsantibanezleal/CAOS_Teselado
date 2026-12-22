import numpy as np
import pytest

from teselado.domain import Domain


def test_grid_basics_and_weights_sum_to_box_measure():
    d = Domain.grid((10, 20), spacing=(0.5, 2.0))
    assert d.kind == "grid" and d.shape == (10, 20) and d.n_values == 200
    w = d.weights()
    assert w.dtype == np.float64 and w.shape == (200,)
    assert np.isclose(w.sum(), (10 * 0.5) * (20 * 2.0))


def test_grid_default_spacing_and_dims():
    for shape in [(7,), (4, 5), (3, 4, 5)]:
        d = Domain.grid(shape)
        assert d.n_values == int(np.prod(shape))
        assert np.allclose(d.weights(), 1.0)
    with pytest.raises(ValueError):
        Domain.grid((2, 2, 2, 2))
    with pytest.raises(ValueError):
        Domain.grid((0, 3))
    with pytest.raises(ValueError):
        Domain.grid((3, 3), spacing=(1.0,))
    with pytest.raises(ValueError):
        Domain.grid((3, 3), spacing=(1.0, -1.0))


def test_latlon_weights_sum_to_sphere_area():
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    d = Domain.latlon(lat, lon)
    assert d.kind == "latlon" and d.shape == (180, 360)
    assert abs(d.weights().sum() - 4.0 * np.pi) < 1e-3


def test_latlon_needs_uniform_spacing():
    d = Domain.latlon(np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        d.weights()


def test_mesh2d_two_triangles_cover_unit_square():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    tri = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    d = Domain.mesh2d(pts, tri)
    assert d.kind == "mesh2d" and d.shape is None and d.n_values == 4
    w = d.weights()
    assert np.isclose(w.sum(), 1.0)
    assert np.allclose(w, [1 / 6 * 2, 1 / 6, 1 / 6 * 2, 1 / 6])
    with pytest.raises(ValueError):
        Domain.mesh2d(pts, np.array([[0, 1, 9]], dtype=np.int64))


def test_pointcloud_weights():
    pts = np.random.default_rng(0).random((10, 3))
    d = Domain.pointcloud(pts)
    assert np.allclose(d.weights(), 0.1)
    w = np.arange(1.0, 11.0)
    assert np.array_equal(Domain.pointcloud(pts, w).weights(), w)
    with pytest.raises(ValueError):
        Domain.pointcloud(pts, w[:5])
    with pytest.raises(ValueError):
        Domain.pointcloud(np.zeros((4, 4)))


def test_hash_identical_across_constructions_and_sensitive():
    rng = np.random.default_rng(1)
    pts = rng.random((20, 2))
    tri = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    w = rng.random(20)
    base = Domain.pointcloud(pts, w).sha256()
    assert base == Domain.pointcloud(pts.copy(), w.copy()).sha256()
    p2 = pts.copy()
    p2[3, 1] += 1e-12
    assert Domain.pointcloud(p2, w).sha256() != base
    w2 = w.copy()
    w2[0] += 1e-12
    assert Domain.pointcloud(pts, w2).sha256() != base
    assert Domain.pointcloud(pts).sha256() != base
    g = Domain.grid((4, 5)).sha256()
    assert g == Domain.grid((4, 5)).sha256()
    assert Domain.grid((4, 5), spacing=(1.0, 1.0000001)).sha256() != g
    assert Domain.grid((5, 4)).sha256() != g
    m = Domain.mesh2d(pts, tri).sha256()
    assert m == Domain.mesh2d(pts.copy(), tri.copy()).sha256()
    assert Domain.mesh2d(pts, np.array([[0, 1, 2], [3, 4, 6]], dtype=np.int64)).sha256() != m
    la = Domain.latlon(np.arange(3.0), np.arange(4.0)).sha256()
    assert Domain.latlon(np.arange(3.0), np.arange(4.0) + 1e-9).sha256() != la
    assert len(g) == 64


def test_to_header_and_points():
    d = Domain.grid((3, 4), spacing=(2.0, 0.5))
    h = d.to_header()
    assert h == {"kind": "grid", "shape": [3, 4], "n_values": 12, "sha256": d.sha256()}
    p = d.points()
    assert p.shape == (12, 2)
    assert np.allclose(p[5], [1 * 2.0, 1 * 0.5])
    ll = Domain.latlon(np.array([10.0, 20.0]), np.array([0.0, 5.0, 10.0]))
    assert np.array_equal(ll.points()[4], [20.0, 5.0])
    m = Domain.pointcloud(np.random.default_rng(0).random((5, 2)))
    assert "shape" not in m.to_header()
    assert m.points().shape == (5, 2)


def test_sha256_is_computed_once(monkeypatch):
    import hashlib

    pts = np.random.default_rng(0).random((20, 2))
    dom = Domain.pointcloud(pts)
    calls = []
    real = hashlib.sha256

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(hashlib, "sha256", counting)
    first = dom.sha256()
    assert len(calls) == 1
    assert dom.sha256() == first and dom.to_header()["sha256"] == first
    assert len(calls) == 1
    # a different instance with the same content hashes on its own and agrees
    assert Domain.pointcloud(pts.copy()).sha256() == first and len(calls) == 2
