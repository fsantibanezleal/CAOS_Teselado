"""Per-region grid offsets of the certified recovery: a value-grid base is shifted per region so its region-mean
rounding error fits the box, the stream that carries the shifts, and the invariants that hold for any shift."""
from __future__ import annotations

import copy
import hashlib

import numpy as np
import pytest
from field_helpers import resealed
from helpers import integral_errors, mesh_domain, power_law_field, region_weights

import teselado.certify as certify
from teselado.certify import AUTO_BETAS, recovery_inputs, regions_for
from teselado.codecs import get
from teselado.codecs.base import Codec, EscapeCoder, register
from teselado.codecs.lorenzo import LorenzoCodec
from teselado.description import Description, DescriptionError, StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints

KS = (1, 4, 16, 32)


def smooth_field(shape, rng, noise=0.01, dtype="float64"):
    """A smooth multi-scale field plus white noise."""
    f = np.zeros(shape)
    for k, g in enumerate(np.meshgrid(*[np.linspace(0.0, 1.0, n) for n in shape], indexing="ij")):
        f += np.sin(2.0 * np.pi * (k + 1.5) * g) + 0.5 * np.cos(7.0 * g + k)
    f += noise * rng.standard_normal(shape)
    return f.astype(dtype)


@register
class _RawBase(Codec):
    """A base that stores the field raw: it holds the bound but quantizes on no value grid."""

    id = "test-raw-base"

    def _encode(self, x, domain, eps):
        return [StreamSpec("residual", "residual", "raw", x.size, x.astype("<f8").tobytes())]

    def _decode(self, streams, domain, eps, dtype, params):
        v = np.frombuffer(streams["residual"], dtype="<f8").copy()
        return v.astype(dtype).reshape(domain.shape)


@register
class _WildGrid(LorenzoCodec):
    """Lorenzo with a violation of 3 eps on every 7th value and on a whole 8 x 8 block of a 32-wide grid."""

    id = "test-wild-grid"

    def _decode(self, streams, domain, eps, dtype, params):
        v = super()._decode(streams, domain, eps, dtype, params).astype(np.float64).reshape(-1)
        idx = np.arange(v.size)
        bad = (idx % 7 == 0) | ((idx // 32 < 8) & (idx % 32 < 8))
        v[bad] += 3.0 * eps
        return v.astype(dtype).reshape(domain.shape)


def _eps_tau(x, dom, rel, block=8, kind="blocks", labels=None):
    span = float(x.max() - x.min())
    eps = rel * span if span > 0 else 1e-3
    lab, n_regions, _, wk = region_weights(dom, kind, block, labels)
    return eps, 0.01 * eps * float(wk.max()), lab, n_regions


def _with_params(desc, **changes):
    header = copy.deepcopy(desc.header)
    for k, v in changes.items():
        if v is None:
            header["codec"]["params"].pop(k, None)
        else:
            header["codec"]["params"][k] = v
    return resealed(header, desc.streams)


def _names(desc):
    return [e["name"] for e in desc.header["streams"]]


def _levels(desc, n_regions):
    entry = next(e for e in desc.header["streams"] if e["name"] == "refine")
    return decode_ints(desc.stream("refine"), entry["count"])[:n_regions]


def _fields():
    rng = np.random.default_rng(5)
    rough = rng.standard_normal((48, 48))
    near_const = 3.0 + 1e-6 * rng.standard_normal((48, 48))
    return {
        "smooth-f32": (smooth_field((64, 64), np.random.default_rng(3), noise=0.01, dtype="float32"), 8),
        "rough-f64": (rough, 8),
        "near-constant": (near_const, 16),
        "power-law": (power_law_field(64, 2.5), 16),
    }


# the definition of a value grid ------------------------------------------------------------------------------------
def test_value_grid_attribute():
    assert Codec.value_grid is False
    assert LorenzoCodec.value_grid is True
    assert type(get("test-raw-base")).value_grid is False


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lorenzo_reconstructs_on_its_value_grid(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((40, 40)) * 10.0 ** rng.integers(-2, 3)
    dom = Domain.grid(x.shape)
    eps = 0.003 * float(x.max() - x.min())
    codec = get("lorenzo")
    desc = codec.encode(x, dom, eps)
    esc, _ = EscapeCoder.decode(desc.stream("escapes"), np.float64)
    y = codec.decode(desc, dom).reshape(-1)
    keep = np.setdiff1d(np.arange(x.size), esc)
    grid = 2.0 * eps * np.rint(x.reshape(-1) / (2.0 * eps))
    assert np.array_equal(y[keep], grid[keep])


# the choice of the offset -------------------------------------------------------------------------------------------
def test_choose_offsets_finds_the_planted_shift():
    dom = Domain.grid((16, 32))
    lab, n_regions = regions_for(dom, "blocks", 8)
    w = dom.weights()
    step, K = 0.02, 16
    want = np.array([5, 0, 15, 7, 3, 11, 9, 1])
    table = np.arange(K) * step / K
    q = np.random.default_rng(0).integers(-20, 20, size=(16, 32)).astype(np.float64)
    x1 = step * q + table[want][lab].reshape(16, 32)  # on region k's grid shifted by table[want[k]]
    got = certify._choose_offsets(x1.reshape(-1), w, lab, n_regions, step, K)
    assert np.array_equal(got, want)


def test_choose_offsets_tie_takes_the_smallest_index():
    dom = Domain.grid((8, 8))
    lab, n_regions = regions_for(dom, "blocks", 8)
    x1 = np.zeros(64)  # on the grid of j = 0: error 0 for j = 0, and the first minimum wins on equal errors
    assert certify._choose_offsets(x1, dom.weights(), lab, n_regions, 0.02, 4).tolist() == [0]


def test_choose_offsets_minimizes_the_weighted_mean_error():
    dom = mesh_domain(9)
    lab, n_regions = regions_for(dom, "leaves", 4)
    w = dom.weights()
    x1 = np.random.default_rng(1).standard_normal(dom.n_values)
    step, K = 0.5, 8
    j = certify._choose_offsets(x1, w, lab, n_regions, step, K)
    table = np.arange(K) * step / K
    E = np.stack(
        [np.bincount(lab, weights=w * (step * np.rint((x1 - o) / step) + o - x1), minlength=n_regions) for o in table],
        axis=1,
    )
    assert np.array_equal(j, np.argmin(np.abs(E), axis=1))


# parameters, stream, header -----------------------------------------------------------------------------------------
def test_offsets_parameter_validation():
    assert get("certified").params["offsets"] == "auto"
    for k in (1, 2, 4, 8, 16, 32, "auto"):
        assert get("certified", offsets=k).params["offsets"] == k
    for bad in (0, 3, 64, -1, 2.0, "16", True, None):
        with pytest.raises(ValueError, match="offsets"):
            get("certified", offsets=bad)


def test_explicit_offsets_refused_for_a_base_without_a_value_grid():
    with pytest.raises(ValueError, match="test-raw-base"):
        get("certified", base="test-raw-base", offsets=4)
    assert get("certified", base="test-raw-base", offsets=1).params["offsets"] == 1
    assert get("certified", base="test-raw-base").params["offsets"] == "auto"


def test_auto_offsets_on_a_base_without_a_value_grid_writes_no_stream():
    x = smooth_field((32, 32), np.random.default_rng(2), noise=0.01)
    dom = Domain.grid(x.shape)
    eps, tau, *_ = _eps_tau(x, dom, 1e-2)
    desc = get("certified", base="test-raw-base", beta=0.05, anchor="none", block=8).encode(x, dom, eps, tau=tau)
    assert "offsets" not in _names(desc)
    assert desc.header["codec"]["params"]["offsets"] == 1


def test_offsets_stream_and_params():
    x = smooth_field((64, 64), np.random.default_rng(4), noise=0.005)
    dom = Domain.grid(x.shape)
    eps, tau, lab, R = _eps_tau(x, dom, 1e-3)
    for anchor in ("none", "means"):
        codec = get("certified", offsets=16, beta=0.08, anchor=anchor, block=8)
        desc = codec.encode(x, dom, eps, tau=tau)
        p = desc.header["codec"]["params"]
        assert p["offsets"] == 16 and p["anchor_base"]["dtype"] == "float64"
        names = _names(desc)
        lead = ["anchor", "offsets"] if anchor == "means" else ["offsets"]
        assert names[: len(lead)] == lead
        entry = next(e for e in desc.header["streams"] if e["name"] == "offsets")
        assert (entry["role"], entry["coder"], entry["count"]) == ("side", "ans-static", R)
        j = decode_ints(desc.stream("offsets"), R)
        assert j.min() >= 0 and j.max() < 16
    one = get("certified", offsets=1, beta=0.08, anchor="none", block=8).encode(x, dom, eps, tau=tau)
    assert "offsets" not in _names(one) and one.header["codec"]["params"]["offsets"] == 1
    assert "anchor_base" not in one.header["codec"]["params"]


def test_auto_offsets_is_recorded_as_a_number_and_never_loses_to_one():
    x = smooth_field((64, 64), np.random.default_rng(4), noise=0.005)
    dom = Domain.grid(x.shape)
    eps, tau, *_ = _eps_tau(x, dom, 1e-3)
    auto = get("certified", beta=0.08, anchor="none", block=8).encode(x, dom, eps, tau=tau)
    one = get("certified", offsets=1, beta=0.08, anchor="none", block=8).encode(x, dom, eps, tau=tau)
    assert auto.header["codec"]["params"]["offsets"] in (1, 16)
    assert auto.payload_bits <= one.payload_bits
    both = get("certified", block=8, mechanism="projection").encode(x, dom, eps, tau=tau)
    assert both.header["codec"]["params"]["beta"] in AUTO_BETAS


def test_auto_betas_grid():
    assert AUTO_BETAS == (0.02, 0.035, 0.05, 0.08, 0.12, 0.16)


def test_decoder_refuses_auto_offsets():
    x = smooth_field((32, 32), np.random.default_rng(2), noise=0.01)
    dom = Domain.grid(x.shape)
    eps, tau, *_ = _eps_tau(x, dom, 1e-2)
    codec = get("certified", offsets=4, beta=0.05, anchor="none", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    with pytest.raises(DescriptionError, match="offsets"):
        codec.decode(_with_params(desc, offsets="auto"), dom)


def test_header_without_offsets_decodes_as_one():
    x = smooth_field((64, 64), np.random.default_rng(3), noise=0.01, dtype="float32")
    dom = Domain.grid(x.shape)
    eps, tau, *_ = _eps_tau(x, dom, 1e-3)
    codec = get("certified", offsets=1, beta=0.05, anchor="none", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    old = _with_params(desc, offsets=None)
    assert "offsets" not in old.header["codec"]["params"]
    assert np.array_equal(codec.decode(old, dom), codec.decode(desc, dom))
    assert np.array_equal(get("certified", block=8).decode(old, dom), codec.decode(desc, dom))


def test_missing_or_corrupt_offsets_stream_is_refused():
    x = smooth_field((32, 32), np.random.default_rng(2), noise=0.01)
    dom = Domain.grid(x.shape)
    eps, tau, *_ = _eps_tau(x, dom, 1e-2)
    codec = get("certified", offsets=4, beta=0.05, anchor="none", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    header = copy.deepcopy(desc.header)
    header["streams"] = [e for e in header["streams"] if e["name"] != "offsets"]
    header["prefixes"] = []
    with pytest.raises(DescriptionError):
        codec.decode(resealed(header, [(n, d) for n, d in desc.streams if n != "offsets"]), dom)
    # a symbol outside 0..K-1
    bad = [(n, d) for n, d in desc.streams]
    k = next(i for i, (n, _) in enumerate(bad) if n == "offsets")
    from teselado.entropy import encode_ints

    bad[k] = ("offsets", encode_ints(np.full(16, 9, dtype=np.int64)))
    header2 = copy.deepcopy(desc.header)
    for e in header2["streams"]:
        if e["name"] == "offsets":
            e["length"] = len(bad[k][1])
    with pytest.raises(DescriptionError, match="offsets"):
        codec.decode(resealed(header2, bad), dom)


# the invariants -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("anchor", ["none", "means"])
@pytest.mark.parametrize("K", KS)
@pytest.mark.parametrize("name", ["smooth-f32", "rough-f64", "near-constant", "power-law"])
def test_bound_and_integrals_hold_for_every_offset_count(name, K, anchor):
    x, block = _fields()[name]
    dom = Domain.grid(x.shape)
    eps, tau, lab, R = _eps_tau(x, dom, 1e-3, block)
    codec = get("certified", offsets=K, beta=0.08, anchor=anchor, block=block)
    desc = codec.encode(x, dom, eps, tau=tau)  # the encoder verifies in process and raises on a violation
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert y.dtype == x.dtype
    assert np.abs(y.astype(np.float64) - x.astype(np.float64)).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau


@pytest.mark.parametrize("K", KS)
def test_bound_and_integrals_hold_on_a_mesh(K):
    dom = mesh_domain(17)
    pts = dom.points()
    x = (1.0 + np.sin(5 * pts[:, 0]) + pts[:, 1]).astype("float32")
    eps, tau, lab, R = _eps_tau(x, dom, 1e-3, 4, "leaves")
    codec = get("certified", offsets=K, beta=0.08, anchor="none", block=4)
    desc = codec.encode(x, dom, eps, tau=tau)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.abs(y.astype(np.float64) - x.astype(np.float64)).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau


@pytest.mark.parametrize("K", [4, 16])
def test_offsets_with_three_functionals_keep_the_bounds(K):
    x = smooth_field((32, 32), np.random.default_rng(9), noise=0.02)
    dom = Domain.grid(x.shape)
    eps, tau, lab, R = _eps_tau(x, dom, 1e-3, 8)
    codec = get("certified", offsets=K, beta=0.08, anchor="none", block=8, functionals=3)
    desc = codec.encode(x, dom, eps, tau=tau)
    y = codec.decode(desc, dom)
    assert np.abs(y - x).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau


@pytest.mark.parametrize("anchor", ["none", "means"])
def test_forced_escapes_keep_box_zero_under_offsets(anchor):
    x = smooth_field((32, 32), np.random.default_rng(12345), noise=0.05)
    dom = Domain.grid(x.shape)
    eps, tau, lab, R = _eps_tau(x, dom, 1e-2, 8)
    codec = get("certified", base="test-wild-grid", offsets=16, beta=0.08, anchor=anchor, block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    esc, _ = EscapeCoder.decode(desc.stream("base.escapes"), np.float64)
    assert esc.size > 0
    inp = recovery_inputs(desc, dom)
    assert np.all(inp["box"][esc] == 0.0)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.abs(y - x).max() <= eps
    assert np.abs(y.reshape(-1)[esc] - x.reshape(-1)[esc]).max() <= 1e-12 * float(np.abs(x).max())
    assert integral_errors(x, y, dom, lab, R).max() <= tau


@pytest.mark.parametrize("ulps", [300, 1000, 3000])
@pytest.mark.parametrize("level", [2.0**10, 2.0**20, 2.0**30])
def test_bound_holds_near_a_power_of_two(level, ulps):
    """The offset adds a float64 value to the base reconstruction; with the values just below a power of two and eps a
    few hundred float spacings wide, a rounding error beyond eps_q + b + delta would break the bound if the arithmetic
    guard did not cover the extra addition."""
    ulp = 2.0**-53 * level  # the spacing of floats just below the power of two
    rng = np.random.default_rng(6)
    x = level * (1.0 - 2.0**-30) + ulp * 200.0 * rng.standard_normal((32, 32)).cumsum(axis=0)
    dom = Domain.grid(x.shape)
    eps = ulp * ulps
    tau = 0.5 * eps * 64
    for K in (1, 16, 32):
        for anchor in ("none", "means"):
            codec = get("certified", offsets=K, beta=0.08, anchor=anchor, block=8)
            desc = codec.encode(x, dom, eps, tau=tau)
            y = codec.decode(desc, dom)
            assert np.abs(y - x).max() <= eps


def test_recovery_inputs_include_the_offsets():
    x = smooth_field((32, 32), np.random.default_rng(2), noise=0.01)
    dom = Domain.grid(x.shape)
    eps, tau, *_ = _eps_tau(x, dom, 1e-3)
    codec = get("certified", offsets=16, beta=0.08, anchor="none", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    inp = recovery_inputs(desc, dom)
    assert np.array_equal(inp["expected_v"].astype(x.dtype), codec.decode(desc, dom).reshape(-1))
    assert np.abs(inp["v0"] - x.reshape(-1)).max() <= inp["eps_q"] + 0.08 * eps + 8 * eps  # v0 is near the field


def test_description_bytes_are_deterministic():
    x = smooth_field((48, 48), np.random.default_rng(2), noise=0.01, dtype="float32")
    dom = Domain.grid(x.shape)
    eps, tau, *_ = _eps_tau(x, dom, 1e-3)
    a = get("certified", block=8).encode(x, dom, eps, tau=tau).to_bytes()
    b = get("certified", block=8).encode(x, dom, eps, tau=tau).to_bytes()
    assert a == b


# the gain -----------------------------------------------------------------------------------------------------------
def test_offsets_remove_the_refinement_of_a_smooth_correlated_field():
    """A narrow bump on a flat background: the base rounds the whole background of a region the same way, so the region
    mean is off by the rounding error of the level (correlated, not independent); the offset moves it inside the box."""
    n = 128
    g = np.arange(n) - n / 2
    x = 1.3 + 99.0 * np.exp(-(g[:, None] ** 2 + g[None, :] ** 2) / (2 * (n / 16) ** 2))
    dom = Domain.grid(x.shape)
    eps, tau, lab, R = _eps_tau(x, dom, 1e-2, 16)
    kw = dict(beta=0.08, anchor="none", block=16)
    plain = get("certified", offsets=1, **kw).encode(x, dom, eps, tau=tau)
    shifted = get("certified", offsets=16, **kw).encode(x, dom, eps, tau=tau)
    assert int((_levels(plain, R) > 0).sum()) > R // 2
    assert int((_levels(shifted, R) > 0).sum()) == 0
    assert shifted.payload_bits < 0.7 * plain.payload_bits


# decoding what 0.01.001 wrote: fixed parameters, streams and decoded values pinned from that release ------------------
def _golden_cases():
    d64 = Domain.grid((64, 64))
    f32 = smooth_field((64, 64), np.random.default_rng(3), noise=0.01, dtype="float32")
    f64 = smooth_field((64, 64), np.random.default_rng(4), noise=0.02)
    mesh = mesh_domain(17)
    xm = (1.0 + np.sin(5 * mesh.points()[:, 0]) + mesh.points()[:, 1]).astype("float32")
    return [
        ("grid-f32-none", f32, d64, dict(beta=0.05, anchor="none", block=8)),
        ("grid-f64-means", f64, d64, dict(beta=0.035, anchor="means", block=16)),
        ("grid-f64-k3", f64, d64, dict(beta=0.08, anchor="none", block=16, functionals=3)),
        ("mesh-f32-none", xm, mesh, dict(beta=0.05, anchor="none", block=4)),
    ]


def _digest(desc, y):
    h = hashlib.sha256()
    for name, data in desc.streams:
        h.update(name.encode() + b"\0" + data)
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()


GOLDEN = {  # sha256 of the streams and the decoded array, computed with the code of v0.01.001
    "grid-f32-none": "7728a22caac755cf2556c587fb4a2fd0c3c8fd0a84047c7de73ab68197bde48b",
    "grid-f64-means": "3f29b9ec4492e9d0bfcc44622eea0510e6ec0254489ed94c6df109e6e64bbee3",
    "grid-f64-k3": "935d3bf5df3b59b3d7198acff0d3a794b278808f0c58dc17af4088831ca16a8d",
    "mesh-f32-none": "7afcbcc6d557ad777e8a0b1acb14215b3de6febc89e9bfab7a08cee8f0b579f0",
}


@pytest.mark.parametrize("case", [c[0] for c in _golden_cases()])
def test_offsets_one_is_the_old_encoder(case):
    name, x, dom, params = next(c for c in _golden_cases() if c[0] == case)
    eps = 1e-3 * float(x.max() - x.min())
    tau = 0.01 * eps * 256
    codec = get("certified", offsets=1, **params)
    desc = codec.encode(x, dom, eps, tau=tau)
    assert _digest(desc, codec.decode(desc, dom)) == GOLDEN[name]
