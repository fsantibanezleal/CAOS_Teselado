import subprocess
import sys

import numpy as np
import pytest
from field_helpers import resealed, smooth_field

from teselado.codecs import EscapeCoder, available, check_input, get, register
from teselado.codecs.base import Codec
from teselado.codecs.lorenzo import LorenzoCodec
from teselado.description import Description, DescriptionError
from teselado.domain import Domain


def _bound_ok(codec, x, dom, eps):
    desc = codec.encode(x, dom, eps)
    desc2 = Description.from_bytes(desc.to_bytes())
    y = codec.decode(desc2, dom)
    assert y.dtype == x.dtype and y.shape == x.shape
    err = np.abs(y.astype(np.float64) - x.astype(np.float64)).max() if x.size else 0.0
    assert err <= eps, (err, eps)
    return desc


def test_registry():
    assert "lorenzo" in available()
    c = get("lorenzo")
    assert isinstance(c, LorenzoCodec) and c.id == "lorenzo" and c.params == {"order": 1}
    assert get("lorenzo", order=1).params == {"order": 1}
    with pytest.raises(KeyError):
        get("nope")
    with pytest.raises(ValueError):
        get("lorenzo", order=2)

    class Dup(Codec):
        id = "lorenzo"

        def _encode(self, *a, **k): ...
        def _decode(self, *a, **k): ...

    with pytest.raises(ValueError):
        register(Dup)


@pytest.mark.parametrize("rel", [1e-2, 1e-3, 1e-4])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("shape", [(500,), (60, 70), (12, 14, 16)])
def test_bound_on_smooth_fields_with_noise(shape, dtype, rel, rng):
    x = smooth_field(shape, rng, noise=0.02, dtype=dtype)
    eps = rel * float(x.max() - x.min())
    _bound_ok(get("lorenzo"), x, Domain.grid(shape), eps)


def test_bound_on_latlon_mesh_and_pointcloud(rng):
    c = get("lorenzo")
    lat, lon = np.linspace(-80, 80, 20), np.linspace(0, 350, 30)
    x = smooth_field((20, 30), rng)
    _bound_ok(c, x, Domain.latlon(lat, lon), 1e-3 * float(np.ptp(x)))
    pts = rng.random((400, 2))
    tri = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    v = np.sin(6 * pts[:, 0]) + np.cos(5 * pts[:, 1]) + 0.01 * rng.standard_normal(400)
    _bound_ok(c, v, Domain.mesh2d(pts, tri), 1e-3 * float(np.ptp(v)))
    p3 = rng.random((300, 3))
    v3 = (p3 ** 2).sum(axis=1).astype("float32")
    _bound_ok(c, v3, Domain.pointcloud(p3), 1e-3 * float(np.ptp(v3)))


def test_edge_shapes_and_constants(rng):
    c = get("lorenzo")
    for shape in [(1,), (1, 1), (1, 9), (9, 1), (1, 1, 1), (2, 1, 5)]:
        x = rng.normal(size=shape)
        _bound_ok(c, x, Domain.grid(shape), 1e-3)
    _bound_ok(c, np.full((8, 8), 3.25), Domain.grid((8, 8)), 1e-3)
    _bound_ok(c, np.full((8, 8), 0.0, dtype="float32"), Domain.grid((8, 8)), 1e-3)
    _bound_ok(c, np.array([7.0]), Domain.grid((1,)), 1e-9)
    x = rng.normal(size=(30, 30))
    rng_x = float(np.ptp(x))
    _bound_ok(c, x, Domain.grid(x.shape), 1e-6 * rng_x)
    _bound_ok(c, x, Domain.grid(x.shape), 10 * rng_x)  # eps larger than the range
    d = _bound_ok(c, x, Domain.grid(x.shape), 10 * rng_x)
    assert d.bpv < 0.1  # one symbol: only the table


def test_extremes_spikes_alternating_and_float32_limits():
    c = get("lorenzo")
    dom = Domain.grid((32, 32))
    x = np.full((32, 32), 1.0, dtype="float32")
    x[5, 7] = 1e6  # a single spike
    _bound_ok(c, x, dom, 1e-3)
    alt = (np.indices((32, 32)).sum(axis=0) % 2 * 2.0 - 1.0) * 1e3
    _bound_ok(c, alt, dom, 1e-3)
    _bound_ok(c, alt.astype("float32"), dom, 1e-3)
    big = np.full((16, 16), np.finfo("float32").max, dtype="float32")
    big[::2] *= -1
    _bound_ok(c, big, Domain.grid((16, 16)), 1e30)
    # eps below one float32 ulp of the values: the escapes must carry them
    v = (np.random.default_rng(3).random((40, 40)) * 1e4).astype("float32")
    d = _bound_ok(c, v, Domain.grid((40, 40)), 1e-9)
    assert d.bpv > 0
    near_ulp = float(np.spacing(np.float32(5e3))) / 2.0
    _bound_ok(c, v, Domain.grid((40, 40)), near_ulp)


def test_escapes_are_used_and_recorded(rng):
    c = get("lorenzo")
    v = (rng.random((50, 50)) * 1e5).astype("float32")
    eps = float(np.spacing(np.float32(5e4))) * 0.3
    d = _bound_ok(c, v, Domain.grid(v.shape), eps)
    esc = [s for s in d.header["streams"] if s["role"] == "escapes"][0]
    assert esc["count"] > 0 and esc["bytes"] > 0
    clean = c.encode(smooth_field((20, 20), rng), Domain.grid((20, 20)), 1e-2)
    esc = [s for s in clean.header["streams"] if s["role"] == "escapes"][0]
    assert esc["count"] == 0 and esc["bytes"] == 0


def test_linear_ramp_has_zero_codes_away_from_edges():
    eps = 0.5
    i, j = np.indices((20, 30))
    x = ((i + 2 * j) * 2.0 * eps).astype(np.float64)
    desc = get("lorenzo").encode(x, Domain.grid(x.shape), eps)
    from teselado.entropy import decode_ints

    res = decode_ints(desc.stream("residual"), x.size).reshape(x.shape)
    assert np.all(res[1:, 1:] == 0)
    assert res[0, 0] == 0
    ramp1d = (np.arange(100) * 2.0 * eps)
    r = decode_ints(get("lorenzo").encode(ramp1d, Domain.grid((100,)), eps).stream("residual"), 100)
    assert np.all(r[1:] == 1) and r[0] == 0


def test_3d_inclusion_exclusion_matches_the_definition(rng):
    q = rng.integers(-50, 50, size=(5, 6, 7)).astype(np.float64)
    eps = 0.5
    desc = get("lorenzo").encode(q, Domain.grid(q.shape), eps)
    from teselado.entropy import decode_ints

    res = decode_ints(desc.stream("residual"), q.size).reshape(q.shape)
    qi = q.astype(np.int64)
    p = np.pad(qi, ((1, 0), (1, 0), (1, 0)))
    expect = (p[1:, 1:, 1:] - p[:-1, 1:, 1:] - p[1:, :-1, 1:] - p[1:, 1:, :-1]
              + p[:-1, :-1, 1:] + p[:-1, 1:, :-1] + p[1:, :-1, :-1] - p[:-1, :-1, :-1])
    assert np.array_equal(res, expect)


def test_bpv_decreases_as_eps_grows(rng):
    x = smooth_field((80, 80), rng, noise=0.02)
    r = float(np.ptp(x))
    c = get("lorenzo")
    bpv = [c.encode(x, Domain.grid(x.shape), e * r).bpv for e in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)]
    assert all(b < a for a, b in zip(bpv, bpv[1:])), bpv


def test_determinism_same_process_and_fresh_processes(rng):
    x = smooth_field((40, 40), rng)
    dom = Domain.grid(x.shape)
    c = get("lorenzo")
    a = c.encode(x, dom, 1e-3).to_bytes()
    assert a == c.encode(x.copy(), dom, 1e-3).to_bytes()
    code = (
        "import numpy as np, sys; from teselado.codecs import get; from teselado.domain import Domain;"
        "x=np.cumsum(np.random.default_rng(0).normal(size=(30,30)),axis=0);"
        "sys.stdout.write(get('lorenzo').encode(x,Domain.grid(x.shape),1e-2).to_bytes().hex())"
    )
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
            for _ in range(2)]
    assert outs[0] == outs[1] and len(outs[0]) > 10


def test_decode_on_another_domain_raises(rng):
    x = smooth_field((12, 12), rng)
    c = get("lorenzo")
    desc = c.encode(x, Domain.grid((12, 12)), 1e-3)
    with pytest.raises(DescriptionError, match="domain"):
        c.decode(desc, Domain.grid((12, 12), spacing=(1.0, 2.0)))
    with pytest.raises(DescriptionError, match="domain"):
        c.decode(desc, Domain.grid((6, 24)))
    other = type("X", (), {})
    desc.header["codec"]["id"] = "other"
    with pytest.raises(DescriptionError, match="codec"):
        c.decode(resealed(desc.header, desc.streams), Domain.grid((12, 12)))
    del other


def test_invalid_input(rng):
    c = get("lorenzo")
    dom = Domain.grid((4, 4))
    x = rng.normal(size=(4, 4))
    bad = x.copy()
    bad[2, 3] = np.nan
    with pytest.raises(ValueError, match=r"index \(2, 3\)"):
        c.encode(bad, dom, 0.1)
    bad[2, 3] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        c.encode(bad, dom, 0.1)
    flat = np.zeros(10)
    flat[7] = -np.inf
    with pytest.raises(ValueError, match="7"):
        c.encode(flat, Domain.grid((10,)), 0.1)
    for e in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            c.encode(x, dom, e)
    with pytest.raises(ValueError):
        c.encode(x[:3], dom, 0.1)  # shape mismatch
    with pytest.raises(ValueError):
        c.encode(x.astype("int32"), dom, 0.1)
    with pytest.raises(ValueError, match="2\\*\\*52"):
        c.encode(x * 1e12, dom, 1e-6)
    with pytest.raises(ValueError, match="conservation"):
        c.encode(x, dom, 0.1, conservation={"tau": 1.0, "regions": "blocks", "n_regions": 1,
                                            "weights": "cell-volume"})
    assert check_input(x, dom, 0.1).shape == (4, 4)


def test_header_records_bound_range_and_dtype(rng):
    x = smooth_field((10, 10), rng, dtype="float32")
    desc = get("lorenzo").encode(x, Domain.grid(x.shape), 0.01, value_range=(-4.0, 4.0))
    h = desc.header
    assert h["value"] == {"dtype": "float32", "min": float(x.min()), "max": float(x.max())}
    assert h["bound"] == {"norm": "linf", "eps": 0.01, "eps_rel": 0.01 / 8.0}
    assert h["codec"]["id"] == "lorenzo" and h["codec"]["params"] == {"order": 1}
    assert [s["name"] for s in h["streams"]] == ["residual", "escapes"]
    assert [s["role"] for s in h["streams"]] == ["residual", "escapes"]
    assert h["streams"][0]["coder"] == "ans-static" and h["streams"][0]["count"] == 100
    h2 = get("lorenzo").encode(x, Domain.grid(x.shape), 0.01, eps_rel=0.5).header
    assert h2["bound"]["eps_rel"] == 0.5


def test_escape_coder_round_trip(rng):
    idx = np.array([0, 3, 4, 1000, 10**9], dtype=np.int64)
    for dt in ("float32", "float64"):
        vals = rng.normal(size=5).astype(dt)
        data = EscapeCoder.encode(idx, vals)
        i2, v2 = EscapeCoder.decode(data, np.dtype(dt))
        assert np.array_equal(i2, idx) and np.array_equal(v2, vals) and v2.dtype == np.dtype(dt)
    assert EscapeCoder.encode(np.array([], dtype=np.int64), np.array([], dtype="float32")) == b""
    i2, v2 = EscapeCoder.decode(b"", np.dtype("float32"))
    assert i2.size == 0 and v2.size == 0
    with pytest.raises(ValueError):
        EscapeCoder.decode(data[:-1], np.dtype("float64"))
