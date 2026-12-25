import numpy as np
import pinned_cases as P
import pytest
from codec_cases import applicable, field_for, make_domain, max_error

from teselado.codecs import NotApplicableError, get
from teselado.description import Description
from teselado.domain import Domain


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
    assert c.params == ({"side_order": "array"} if cid == "sperr" else {"value_order": "morton"})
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


@pytest.mark.parametrize("cid", ["sz3", "zfp", "sperr"])
@pytest.mark.parametrize("shape", [(32, 96), (12, 20, 44)])
def test_a_library_reads_the_sides_of_the_array_in_their_order(cid, shape):
    """A field whose sides differ costs about the same when it is given transposed; a library that reads the sides
    reversed sees the values scrambled and spends far more bits (the SPERR filter does by default)."""
    x = P.field(shape, noise=0.0)
    eps = 1e-3 * float(x.max() - x.min())
    as_given = get(cid).encode(x, Domain.grid(shape), eps).payload_bits
    turned = get(cid).encode(np.ascontiguousarray(x.T), Domain.grid(shape[::-1]), eps).payload_bits
    assert 0.8 < as_given / turned < 1.25, (as_given, turned)
    if cid == "sperr":
        reversed_sides = get(cid, side_order="reversed").encode(x, Domain.grid(shape), eps).payload_bits
        assert reversed_sides > 1.5 * as_given


@pytest.mark.parametrize(
    "name, cid, kind",
    [
        ("external-sperr-grid", "sperr", "grid"),
        ("external-certified-sperr", "certified", "grid"),
        ("external-sz3-mesh", "sz3", "mesh"),
    ],
)
def test_descriptions_of_0_1_5_decode_to_the_same_values(name, cid, kind):
    """SPERR's descriptions without ``side_order`` have the sides reversed, alone and as the base of the recovery."""
    desc = Description.from_bytes((P.PINNED / f"{name}.tsd").read_bytes())
    params = desc.header["codec"]["params"]
    assert not {"side_order", "value_order"} & (set(params) | set(params.get("base_params", {})))
    codec = get(cid, base="sperr", block=8) if cid == "certified" else get(cid)
    assert np.array_equal(codec.decode(desc, P.domain_of(kind)), np.load(P.PINNED / f"{name}.npy"))


def test_the_header_records_the_order_of_the_sides_and_only_a_changed_order_of_the_values():
    dom, mesh = make_domain("grid2"), make_domain("mesh2d")
    x, m = field_for(dom), field_for(mesh)
    assert get("sperr").encode(x, dom, 1e-2).header["codec"]["params"] == {"side_order": "array"}
    under = get("certified", base="sperr").encode(x, dom, 1e-2, tau=1e-2).header["codec"]["params"]
    assert under["base_params"] == {"side_order": "array"}
    assert get("sz3").encode(m, mesh, 1e-2).header["codec"]["params"] == {}
    assert get("sz3", value_order="stored").encode(m, mesh, 1e-2).header["codec"]["params"] == {"value_order": "stored"}
    old = Description.from_bytes((P.PINNED / "external-sz3-mesh.tsd").read_bytes())
    again = get("sz3").encode(P.field_of(P.domain_of("mesh")), P.domain_of("mesh"), old.header["bound"]["eps"])
    assert again.stream("external") == old.stream("external")  # the default order writes the bytes of before


@pytest.mark.parametrize("cid", ["sz3", "zfp"])
@pytest.mark.parametrize("kind", ["mesh2d", "pointcloud", "pointcloud3d"])
def test_the_values_of_a_mesh_can_be_given_in_their_stored_order(cid, kind):
    dom = make_domain(kind)
    x = field_for(dom)
    eps = 1e-3 * float(x.max() - x.min())
    c = get(cid, value_order="stored")
    desc, back = _round_trip(c, x, dom, eps)
    assert max_error(get(cid), back, dom, x) <= eps  # the header, not the reader, says which order it is
    line = Domain.grid((dom.n_values,))
    assert desc.stream("external") == get(cid).encode(x, line, eps).stream("external")
    assert desc.stream("external") != get(cid).encode(x, dom, eps).stream("external")
    on_grid = make_domain("grid2")
    g = field_for(on_grid)
    assert c.encode(g, on_grid, eps).stream("external") == get(cid).encode(g, on_grid, eps).stream("external")


@pytest.mark.parametrize(
    "cid, params",
    [
        ("sperr", {"side_order": "x"}),
        ("sperr", {"value_order": "stored"}),
        ("sz3", {"value_order": "file"}),
        ("zfp", {"side_order": "array"}),
        ("zstd", {"value_order": "stored"}),
    ],
)
def test_an_unknown_order_is_refused(cid, params):
    with pytest.raises(ValueError):
        get(cid, **params)
