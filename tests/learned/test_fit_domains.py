"""``fit`` over one domain per field: the set-field and tessellation codecs on meshes of different sizes."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

from learned_cases import PARAMS, eps_of, field_on, make_domain, max_ratio, train_fields  # noqa: E402

import teselado.learned  # noqa: E402,F401  (registers the codecs)
from teselado.codecs import get  # noqa: E402
from teselado.domain import Domain  # noqa: E402

TINY_TESS = {"width": 32, "siren_width": 16, "p_max": 16, "p_min": 4, "l_max": 128, "l_min": 16}
PARAMS_OF = {"set-field": PARAMS["set-field"], "tessellation": TINY_TESS}


def random_domain(n: int, seed: int) -> Domain:
    """A random point set in the unit square: a Delaunay mesh on odd seeds, a point cloud on even ones."""
    pts = np.random.default_rng(seed).random((n, 2))
    if seed % 2:
        from scipy.spatial import Delaunay

        return Domain.mesh2d(pts, Delaunay(pts).simplices)
    return Domain.pointcloud(pts)


def mesh_set(count: int, lo: int = 900, hi: int = 3000, base: int = 100):
    sizes = np.linspace(lo, hi, count).astype(int)
    doms = [random_domain(int(n), base + i) for i, n in enumerate(sizes)]
    return doms, [field_on(d, seed=base + i) for i, d in enumerate(doms)]


@pytest.mark.parametrize("cid", ["set-field", "tessellation"])
def test_trains_on_per_field_meshes(cid):
    pytest.importorskip("scipy")
    doms, fields = mesh_set(8)
    train, held = (doms[:6], fields[:6]), (doms[6:], fields[6:])
    codec = get(cid, **PARAMS_OF[cid])
    rec = codec.fit(train[1], train[0], steps=60, batch=16, lr=2e-3, warmup=6, seed=0,
                    val_samples=held[1], val_domains=held[0], eval_every=30)
    assert rec["n_train"] == 6 and rec["n_val"] == 2 and rec["val_source"] == "given"
    assert [s for s, _ in rec["curve"]] == [30, 60] and np.isfinite(rec["val_rel_l2"])
    for dom, x in list(zip(*train)) + list(zip(*held)):
        eps = eps_of(x, 0.01)
        dec = codec.decode(codec.encode(x, dom, eps), dom)
        assert max_ratio(dec, x, eps) <= 1.0


def test_setfield_trains_on_per_field_meshes():
    test_trains_on_per_field_meshes("set-field")


def test_tessellation_trains_on_per_field_meshes():
    test_trains_on_per_field_meshes("tessellation")


@pytest.mark.parametrize("cid", ["set-field", "tessellation"])
def test_identical_domains_equal_single_domain(cid):
    dom = make_domain("mesh2d")
    fields = [field_on(dom, seed=s) for s in range(5)]
    kw = dict(steps=10, batch=6, lr=2e-3, warmup=2, seed=3, eval_every=5)
    a, b = get(cid, **PARAMS_OF[cid]), get(cid, **PARAMS_OF[cid])
    a.fit(fields, dom, **kw)
    same = [Domain.mesh2d(dom.coords.copy(), dom.triangles.copy()) for _ in fields]
    b.fit(fields, same, **kw)
    assert a.state_sha256 == b.state_sha256


def test_grid_codec_refuses_distinct_domains():
    doms = [Domain.grid((32, 32)), Domain.grid((24, 40))]
    fields = [np.zeros(d.shape, dtype=np.float32) + i for i, d in enumerate(doms)]
    with pytest.raises(ValueError, match="fsq"):
        get("fsq", **PARAMS["fsq"]).fit(fields, doms, steps=1)


def test_grid_codec_accepts_identical_domains():
    dom = Domain.grid((32, 32))
    fields = train_fields(5, (32, 32))
    kw = dict(steps=4, batch=4, lr=1e-3, warmup=1, seed=0, eval_every=2)
    a, b = get("fsq", **PARAMS["fsq"]), get("fsq", **PARAMS["fsq"])
    a.fit(fields, dom, **kw)
    b.fit(fields, [Domain.grid((32, 32)) for _ in fields], **kw)
    assert a.state_sha256 == b.state_sha256


def test_length_mismatch_refused():
    doms, fields = mesh_set(4, 200, 300)
    codec = get("set-field", **PARAMS["set-field"])
    with pytest.raises(ValueError, match=r"3.*4|4.*3"):
        codec.fit(fields, doms[:3], steps=1)
    with pytest.raises(ValueError, match=r"2.*1|1.*2"):
        codec.fit(fields[:3], doms[:3], steps=1, val_samples=fields[3:], val_domains=doms[2:])
    with pytest.raises(ValueError, match="val_domains"):
        codec.fit(fields[:3], doms[:3], steps=1, val_samples=fields[3:])
    with pytest.raises(ValueError, match="val_domains"):
        codec.fit(fields, doms, steps=1, val_domains=doms[:1])


def test_field_size_mismatch_names_its_index():
    doms, fields = mesh_set(3, 200, 300)
    fields[1] = fields[1][:-5]
    with pytest.raises(ValueError, match="field 1"):
        get("set-field", **PARAMS["set-field"]).fit(fields, doms, steps=1)


@pytest.mark.parametrize("cid", ["set-field", "tessellation"])
def test_holdout_takes_matching_domains(cid):
    doms, fields = mesh_set(20, 150, 300)
    codec = get(cid, **PARAMS_OF[cid])
    seen = []
    orig = codec._validate

    def spy(module, ctx, flds, domain, lo, hi, device):
        seen.append((len(flds), [d.sha256() for d in domain]))
        return orig(module, ctx, flds, domain, lo, hi, device)

    codec._validate = spy
    rec = codec.fit(fields, doms, steps=2, batch=4, lr=1e-3, warmup=1, seed=0, eval_every=2)
    assert rec["val_source"] == "holdout" and rec["n_val"] == 2 and rec["n_train"] == 18
    assert seen == [(2, [d.sha256() for d in doms[-2:]])]


@pytest.mark.parametrize("cid,attr", [("set-field", "_tess"), ("tessellation", "_trees")])
def test_lru_cache_bounded(cid, attr):
    doms, fields = mesh_set(70, 80, 120, base=300)
    params = {**PARAMS_OF[cid]}
    params.update({"leaf": 16} if cid == "set-field" else {"l_max": 64, "l_min": 16})
    codec = get(cid, **params)
    codec.fit(fields, doms, steps=3, batch=128 if cid == "set-field" else 64, lr=1e-3, warmup=1, seed=0,
              eval_every=3)
    assert 0 < len(getattr(codec, attr)) <= 64
    for name in ("_pts", "_tctx"):
        if hasattr(codec, name):
            assert len(getattr(codec, name)) <= 64


def test_multi_domain_flags():
    assert get("set-field").multi_domain and get("tessellation").multi_domain
    assert not get("fsq").multi_domain
