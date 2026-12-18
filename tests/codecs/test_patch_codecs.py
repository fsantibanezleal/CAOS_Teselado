import numpy as np
import pytest
from codec_cases import GRID_ONLY, PARAMS, PATCH, field_for, fitted, make_domain, max_error

from teselado.codecs import NotApplicableError, get
from teselado.description import Description, DescriptionError
from teselado.domain import Domain

TRAINABLE = ["patch-pca", "shape-gain-vq"]


def _span(x):
    return float(x.max() - x.min())


# bound -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", PATCH)
@pytest.mark.parametrize("rel", [1e-2, 1e-3, 1e-4])
def test_bound_on_the_2d_field_at_three_bounds(cid, rel):
    dom = make_domain("grid2")
    x = field_for(dom)
    eps = rel * _span(x)
    c = fitted(cid, dom)
    desc = c.encode(x, dom, eps)
    assert max_error(c, Description.from_bytes(desc.to_bytes()), dom, x) <= eps
    assert desc.stream("escapes") == b""  # the residual stage holds the bound on its own on this field


@pytest.mark.parametrize("cid", PATCH)
@pytest.mark.parametrize("kind", ["grid1", "grid3", "latlon", "grid2-ragged", "mesh2d", "pointcloud", "pointcloud3d"])
def test_bound_on_every_domain_kind(cid, kind):
    dom = make_domain(kind)
    x = field_for(dom)
    eps = 1e-3 * _span(x)
    if cid in GRID_ONLY and dom.shape is None:
        for fields in (x,):
            with pytest.raises(NotApplicableError, match="mesh|point"):
                get(cid, **PARAMS.get(cid, {})).fit([fields], dom)
            with pytest.raises(NotApplicableError):
                get(cid, **PARAMS.get(cid, {})).encode(fields, dom, eps)
        return
    c = fitted(cid, dom)
    desc = c.encode(x, dom, eps)
    assert max_error(c, Description.from_bytes(desc.to_bytes()), dom, x) <= eps


@pytest.mark.parametrize("cid", PATCH)
def test_float32_input_returns_float32_within_eps(cid):
    dom = make_domain("grid2-ragged")
    x = field_for(dom, dtype="float32")
    for rel in (1e-3, 1e-6):
        eps = rel * _span(x)
        c = fitted(cid, dom)
        y = c.decode(c.encode(x, dom, eps), dom)
        assert y.dtype == np.float32
        assert float(np.abs(y.astype(np.float64) - x.astype(np.float64)).max()) <= eps


@pytest.mark.parametrize("cid", PATCH)
def test_edge_fields(cid):
    dom = make_domain("grid2-ragged")
    base = field_for(dom)
    spike = np.zeros(dom.shape)
    spike[37, 41] = 5.0
    cases = [
        (np.full(dom.shape, 2.5), 1e-3),
        (np.zeros(dom.shape), 1e-3),
        (spike, 1e-3),
        (base, 10.0 * _span(base)),
        (base, 1e-6 * _span(base)),
        (np.random.default_rng(9).normal(size=dom.shape), 1e-2),
    ]
    c = fitted(cid, dom)
    for x, eps in cases:
        desc = c.encode(x, dom, eps)
        assert max_error(c, Description.from_bytes(desc.to_bytes()), dom, x) <= eps


@pytest.mark.parametrize("cid", PATCH)
def test_tiny_fields_smaller_than_a_patch(cid):
    dom = Domain.grid((5, 3))
    x = np.arange(15.0).reshape(5, 3)
    c = fitted(cid, make_domain("grid2"))
    desc = c.encode(x, dom, 0.05)
    assert max_error(c, Description.from_bytes(desc.to_bytes()), dom, x) <= 0.05


# streams, accounting, determinism ---------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", PATCH)
def test_stream_layout_and_bits_accounting(cid):
    dom = make_domain("grid2-ragged")
    x = field_for(dom)
    c = fitted(cid, dom)
    desc = Description.from_bytes(c.encode(x, dom, 1e-3 * _span(x)).to_bytes())
    names = [n for n, _ in desc.streams]
    roles = {s["name"]: (s["role"], s["coder"]) for s in desc.header["streams"]}
    assert names[-1] == "escapes" and names[0] == "side" and "residual" in names
    assert roles["side"][0] == "side" and roles["residual"] == ("residual", "ans-static")
    assert all(roles[n] == ("symbols", "ans-static") for n in names if n.startswith("symbols"))
    assert any(n.startswith("symbols") for n in names)
    assert desc.payload_bits == 8 * sum(len(d) for _, d in desc.streams)
    if cid == "patch-pca":
        assert len(desc.stream("side")) == 2
    if cid == "shape-gain-vq":
        assert "symbols.gain" in names and "symbols.index" in names


@pytest.mark.parametrize("cid", PATCH)
def test_determinism_same_input_params_state_same_bytes(cid):
    dom = make_domain("grid2")
    x = field_for(dom)
    eps = 1e-3 * _span(x)
    a = fitted(cid, dom).encode(x, dom, eps).to_bytes()
    b = fitted(cid, dom).encode(x, dom, eps).to_bytes()
    assert a == b


def test_parameters_are_validated():
    for cid, bad in [
        ("patch-pca", {"patch": 1}), ("patch-pca", {"max_components": 0}), ("patch-pca", {"x": 1}),
        ("shape-gain-vq", {"codebook_bits": 0}), ("shape-gain-vq", {"patch": "8"}),
        ("legendre", {"max_degree": -1}), ("legendre", {"patch": True}), ("legendre", {"state_sha256": "ab"}),
    ]:
        with pytest.raises(ValueError):
            get(cid, **bad)
    assert get("patch-pca").params == {"patch": 8, "max_components": 32}
    assert get("shape-gain-vq").params == {"patch": 8, "codebook_bits": 8}
    assert get("legendre").params == {"patch": 8, "max_degree": 4}
    assert not getattr(get("legendre"), "trainable", False)
    assert get("patch-pca").trainable and get("shape-gain-vq").trainable


@pytest.mark.parametrize("cid", ["zstd", "sz3", "zfp", "sperr", "patch-pca", "shape-gain-vq", "legendre"])
def test_bit_exact_decode_is_false(cid):
    assert get(cid).bit_exact_decode is False


# trainable state --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", TRAINABLE)
def test_encode_and_decode_need_a_state(cid):
    dom = make_domain("grid2")
    x = field_for(dom)
    c = get(cid, **PARAMS.get(cid, {}))
    assert c.state_sha256 is None and c.state_bytes == 0
    with pytest.raises(RuntimeError, match="state"):
        c.encode(x, dom, 1e-2)
    desc = fitted(cid, dom).encode(x, dom, 1e-2)
    with pytest.raises(RuntimeError, match="state"):
        c.decode(desc, dom)


@pytest.mark.parametrize("cid", TRAINABLE)
def test_state_save_load_hash_and_header(cid, tmp_path):
    dom = make_domain("grid2")
    x = field_for(dom)
    c = fitted(cid, dom)
    path = tmp_path / "state.bin"
    c.save_state(path)
    assert c.state_bytes == path.stat().st_size > 0
    assert len(c.state_sha256) == 64
    d = get(cid, **PARAMS.get(cid, {}))
    d.load_state(path)
    assert d.state_sha256 == c.state_sha256 and d.state_bytes == c.state_bytes
    eps = 1e-3 * _span(x)
    da, db = c.encode(x, dom, eps), d.encode(x, dom, eps)
    assert da.to_bytes() == db.to_bytes()
    assert da.header["codec"]["params"]["state_sha256"] == c.state_sha256
    assert np.array_equal(c.decode(db, dom), d.decode(da, dom))


@pytest.mark.parametrize("cid", TRAINABLE)
def test_decode_refuses_a_description_from_another_state(cid):
    dom = make_domain("grid2")
    x = field_for(dom)
    c1 = fitted(cid, dom)
    c2 = get(cid, **PARAMS.get(cid, {}))
    c2.fit([field_for(dom, seed=s, noise=0.3) for s in range(7, 11)], dom, seed=5)
    assert c1.state_sha256 != c2.state_sha256
    desc = c1.encode(x, dom, 1e-2)
    with pytest.raises(DescriptionError) as err:
        c2.decode(desc, dom)
    assert c1.state_sha256 in str(err.value) and c2.state_sha256 in str(err.value)


@pytest.mark.parametrize("cid", TRAINABLE)
def test_fit_is_deterministic_and_seeded(cid):
    dom = make_domain("grid2")
    samples = [field_for(dom, seed=s) for s in range(1, 5)]
    kw = PARAMS.get(cid, {})
    a, b, c = (get(cid, **kw) for _ in range(3))
    a.fit(samples, dom, seed=1, max_patches=300)
    b.fit(samples, dom, seed=1, max_patches=300)
    c.fit(samples, dom, seed=2, max_patches=300)
    assert a.state_sha256 == b.state_sha256
    assert a.state_sha256 != c.state_sha256


@pytest.mark.parametrize("cid", TRAINABLE)
def test_load_state_rejects_garbage_and_wrong_codec_state(cid, tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"not a state")
    with pytest.raises(ValueError):
        get(cid, **PARAMS.get(cid, {})).load_state(bad)
    other = "shape-gain-vq" if cid == "patch-pca" else "patch-pca"
    dom = make_domain("grid2")
    fitted(other, dom).save_state(tmp_path / "other.bin")
    with pytest.raises(ValueError, match="state"):
        get(cid, **PARAMS.get(cid, {})).load_state(tmp_path / "other.bin")


@pytest.mark.parametrize("cid", TRAINABLE)
def test_state_fitted_for_another_dimension_is_refused(cid):
    c = fitted(cid, make_domain("grid2"))
    dom3 = make_domain("grid3")
    with pytest.raises(NotApplicableError, match="2"):
        c.encode(field_for(dom3), dom3, 1e-2)


def test_patch_pca_basis_is_orthonormal_and_state_is_float64():
    c = fitted("patch-pca", make_domain("grid2"))
    basis = c._state["basis"]
    assert basis.dtype == np.float64 and basis.shape[0] == 64
    assert np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10)


def test_shape_gain_codebook_has_the_requested_size_and_unit_codewords():
    c = fitted("shape-gain-vq", make_domain("grid2"))
    cb = c._state["codebook"]
    assert cb.shape == (2 ** 5, 64)
    assert np.allclose(np.linalg.norm(cb, axis=1), 1.0)


def test_shape_gain_fit_needs_enough_patches():
    dom = Domain.grid((16, 16))
    with pytest.raises(ValueError, match="patches"):
        get("shape-gain-vq", codebook_bits=8).fit([field_for(dom)], dom)


def test_patch_pca_search_picks_zero_components_for_a_constant_field_and_more_for_texture():
    dom = make_domain("grid2")
    c = fitted("patch-pca", dom)
    flat = c.encode(np.full(dom.shape, 3.0), dom, 1e-3)
    assert flat.stream("side")[0] == 0
    x = field_for(dom, noise=0.0)
    rich = c.encode(x, dom, 1e-4 * _span(x))
    assert rich.stream("side")[0] > 0


def test_legendre_degree_side_stream_and_lowered_degree_on_sparse_leaves():
    dom = make_domain("pointcloud3d")
    x = field_for(dom)
    c = get("legendre", patch=4, max_degree=4)
    desc = c.encode(x, dom, 1e-3 * _span(x))
    assert desc.header["codec"]["params"] == {"patch": 4, "max_degree": 4}
    assert max_error(c, desc, dom, x) <= 1e-3 * _span(x)
    roles = {s["name"]: s["role"] for s in desc.header["streams"]}
    assert roles["side"] == "side" and roles["symbols"] == "symbols"


def test_legendre_beats_zero_degree_on_a_polynomial_field():
    dom = Domain.grid((64, 64))
    g = np.linspace(-1, 1, 64)
    x = 1.0 + 0.5 * g[:, None] + 0.25 * g[None, :] ** 2 - 0.3 * g[:, None] * g[None, :]
    eps = 1e-4
    c = get("legendre", max_degree=4)
    full = c.encode(x, dom, eps)
    low = get("legendre", max_degree=0).encode(x, dom, eps)
    assert full.payload_bits < low.payload_bits
    assert max_error(c, full, dom, x) <= eps


@pytest.mark.parametrize("kind", ["grid1", "grid2", "grid3"])
def test_field_level_choice_not_worse_than_any_fixed_degree(kind):
    dom = make_domain(kind)
    x = field_for(dom)
    eps = 1e-3 * _span(x)
    chosen = get("legendre").encode(x, dom, eps)
    fixed = {}
    for d in range(5):
        c = get("legendre", fixed_degree=d)
        desc = c.encode(x, dom, eps)
        assert max_error(c, Description.from_bytes(desc.to_bytes()), dom, x) <= eps
        fixed[d] = desc.payload_bits
    print(f"legendre {kind}: chosen {chosen.payload_bits}, fixed {fixed}")
    assert chosen.payload_bits <= 1.02 * min(fixed.values())
    assert get("legendre", fixed_degree=None).params == {"patch": 8, "max_degree": 4}
    assert get("legendre", fixed_degree=2).params["fixed_degree"] == 2
    with pytest.raises(ValueError):
        get("legendre", fixed_degree=5)
