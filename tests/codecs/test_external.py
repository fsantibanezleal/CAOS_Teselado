import numpy as np
import pytest
from codec_cases import applicable, field_for, make_domain, max_error

from teselado.codecs import NotApplicableError, get
from teselado.description import Description


def _round_trip(codec, x, dom, eps):
    desc = codec.encode(x, dom, eps)
    return desc, Description.from_bytes(desc.to_bytes())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["grid1", "grid2", "grid3", "latlon", "mesh2d", "pointcloud"])
def test_zstd_is_exact_and_counts_its_stream(kind, dtype):
    dom = make_domain(kind)
    x = field_for(dom, dtype=dtype)
    c = get("zstd")
    assert c.params == {"level": 19}
    desc, back = _round_trip(c, x, dom, 1e-3)
    y = c.decode(back, dom)
    assert y.dtype == x.dtype and np.array_equal(y, x)
    names = [n for n, _ in desc.streams]
    assert names == ["lossless", "escapes"]
    spec = {s["name"]: s for s in desc.header["streams"]}
    assert (spec["lossless"]["role"], spec["lossless"]["coder"]) == ("lossless", "zstd")
    assert desc.payload_bits == 8 * len(desc.stream("lossless"))
    assert desc.stream("escapes") == b""


def test_zstd_level_param_and_validation():
    assert get("zstd", level=3).params == {"level": 3}
    for bad in (0, 23, 2.5, True, "x"):
        with pytest.raises(ValueError):
            get("zstd", level=bad)
    with pytest.raises(ValueError):
        get("zstd", other=1)


@pytest.mark.parametrize("cid", ["sz3", "zfp", "sperr"])
@pytest.mark.parametrize("rel", [1e-2, 1e-3, 1e-4])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_external_bound_on_the_smooth_2d_field(cid, rel, dtype):
    dom = make_domain("grid2")
    x = field_for(dom, dtype=dtype)
    eps = rel * float(x.max() - x.min())
    c = get(cid)
    assert c.params == {}
    desc, back = _round_trip(c, x, dom, eps)
    assert max_error(c, back, dom, x) <= eps
    assert desc.stream("escapes") == b""  # the library holds eps on its own on this field: no escapes needed
    assert [n for n, _ in desc.streams] == ["external", "escapes"]
    spec = {s["name"]: s for s in desc.header["streams"]}
    assert (spec["external"]["role"], spec["external"]["coder"]) == ("external", "external")
    assert spec["external"]["count"] == x.size


@pytest.mark.parametrize("cid", ["sz3", "zfp", "sperr"])
@pytest.mark.parametrize("kind", ["grid1", "grid3", "latlon", "mesh2d", "pointcloud", "pointcloud3d", "grid2-ragged"])
def test_external_bound_on_every_domain(cid, kind):
    dom = make_domain(kind)
    x = field_for(dom)
    eps = 1e-3 * float(x.max() - x.min())
    c = get(cid)
    if not applicable(cid, dom):
        with pytest.raises(NotApplicableError):
            c.encode(x, dom, eps)
        return
    _, back = _round_trip(c, x, dom, eps)
    assert max_error(c, back, dom, x) <= eps


def test_sperr_refuses_a_size_one_axis():
    from teselado.domain import Domain

    dom = Domain.grid((1, 50))
    with pytest.raises(NotApplicableError, match="axis"):
        get("sperr").encode(np.zeros((1, 50)), dom, 0.1)


@pytest.mark.parametrize("cid", ["zstd", "sz3", "zfp", "sperr"])
def test_edge_fields_hold_the_bound(cid):
    dom = make_domain("grid2")
    rng = np.random.default_rng(5)
    base = field_for(dom)
    span = float(base.max() - base.min())
    spike = np.zeros(dom.shape)
    spike[37, 41] = 5.0
    cases = [
        (np.full(dom.shape, 2.5), 1e-3),
        (spike, 1e-3),
        (base, 10.0 * span),
        (base, 1e-6 * span),
        (base.astype("float32"), 1e-6 * span),
        (rng.normal(size=dom.shape), 1e-2),
    ]
    c = get(cid)
    for x, eps in cases:
        _, back = _round_trip(c, x, dom, eps)
        assert max_error(c, back, dom, x) <= (0.0 if cid == "zstd" else eps)


@pytest.mark.parametrize("cid", ["zstd", "sz3", "zfp", "sperr"])
def test_bits_accounting_counts_every_stream(cid):
    dom = make_domain("grid2")
    x = field_for(dom, dtype="float32")
    desc, back = _round_trip(get(cid), x, dom, 1e-3 * float(x.max() - x.min()))
    assert back.payload_bits == 8 * sum(len(d) for _, d in back.streams) == desc.payload_bits
    assert [s["bytes"] for s in desc.header["streams"]] == [len(d) for _, d in desc.streams]


@pytest.mark.parametrize("cid", ["zstd", "sz3", "zfp", "sperr"])
def test_external_determinism(cid):
    dom = make_domain("grid2")
    x = field_for(dom)
    eps = 1e-3 * float(x.max() - x.min())
    assert get(cid).encode(x, dom, eps).to_bytes() == get(cid).encode(x, dom, eps).to_bytes()


def test_zfp_float32_decode_stays_within_eps_in_the_source_dtype():
    dom = make_domain("grid3")
    x = field_for(dom, dtype="float32")
    for rel in (1e-2, 1e-4, 1e-6):
        eps = rel * float(x.max() - x.min())
        c = get("zfp")
        y = c.decode(c.encode(x, dom, eps), dom)
        assert y.dtype == np.float32
        assert float(np.abs(y.astype(np.float64) - x.astype(np.float64)).max()) <= eps


def test_decode_refuses_a_foreign_description():
    dom = make_domain("grid2")
    x = field_for(dom)
    desc = get("sz3").encode(x, dom, 1e-2)
    from teselado.description import DescriptionError

    with pytest.raises(DescriptionError, match="codec mismatch"):
        get("zfp").decode(desc, dom)
