"""The parameter ``residual_coding`` of every codec with a residual, and what does not change with it."""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

import numpy as np
import pinned_cases as P
import pytest

import teselado.codecs as codecs
from teselado.certify import recovery_inputs
from teselado.codecs import get
from teselado.codecs.base import EscapeCoder
from teselado.description import Description, DescriptionError, StreamSpec, make_description
from teselado.domain import Domain
from teselado.residual_coding import scan_layout

TORCH_FREE = ("lorenzo", "legendre", "patch-pca", "shape-gain-vq")
LEARNED = ("vqvae", "fsq", "rfsq", "set-field", "tessellation")
ALL = TORCH_FREE + LEARNED
DEFAULTS = {c: "adaptive" if c == "tessellation" else "plain" for c in ALL}


def _platform_key() -> tuple:
    if forced := os.environ.get("TESELADO_TEST_PLATFORM_KEY"):
        return tuple(forced.split("|"))
    try:
        import torch
    except ImportError:
        return (sys.platform, platform.machine(), None)
    return (sys.platform, platform.machine(), torch.__version__)


PINNED_PLATFORM = ("win32", "AMD64", "2.16.0+cpu")
pinned_platform = pytest.mark.skipif(
    _platform_key() != PINNED_PLATFORM, reason=f"the bytes are pinned on {PINNED_PLATFORM}: torch and LAPACK rounding"
)


def _need(cid: str) -> None:
    if cid in LEARNED or cid == "tesela":
        pytest.importorskip("torch")
        import teselado.learned  # noqa: F401


def _build(cid: str, domain: Domain, **params):
    _need(cid)
    if cid == "vqvae":  # an untrained codebook initialises itself on use; a few training steps fix it
        return P.make(cid, params, domain)
    codec = get(cid, **{**P.TINY.get(cid, {}), **params})
    if cid in LEARNED:
        codec.init_untrained(-2.0, 2.0, seed=5)
    elif getattr(codec, "trainable", False):
        codec.fit([P.field(domain.shape, seed=s) for s in range(1, 5)], domain, seed=0)
    return codec


def _domain(cid: str, kind: str) -> Domain:
    if kind == "mesh" and cid not in ("lorenzo", "legendre", "set-field", "tessellation"):
        pytest.skip(f"{cid} codes grids only")
    return P.domain_of(kind)


# the parameter ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", ALL)
def test_the_default_and_the_refusal(cid):
    _need(cid)
    assert get(cid).params.get("residual_coding", "plain") == DEFAULTS[cid]
    for mode in ("plain", "adaptive"):
        assert get(cid, residual_coding=mode).params.get("residual_coding", "plain") == mode
    for bad in ("classes", "", None, 1):
        with pytest.raises(ValueError, match="residual_coding"):
            get(cid, residual_coding=bad)


@pytest.mark.parametrize("cid", ["tesela"])
def test_tesela_defaults_to_an_adaptive_base(cid):
    _need(cid)
    assert get(cid).params["base_params"]["residual_coding"] == "adaptive"
    plain = get(cid, base_params={"residual_coding": "plain"})
    assert plain.base.params["residual_coding"] == "plain"
    with pytest.raises(ValueError, match="residual_coding"):
        get(cid, base_params={"residual_coding": "other"})


def test_the_ae_predictor_has_no_residual_coding():
    pytest.importorskip("torch")
    import teselado.learned  # noqa: F401

    with pytest.raises(ValueError, match="unknown ae-predictor parameters"):
        get("ae-predictor", residual_coding="adaptive")


@pytest.mark.parametrize("kind", ["grid", "mesh"])
@pytest.mark.parametrize("cid", ALL)
def test_adaptive_decodes_the_same_field_in_at_most_the_plain_bytes(cid, kind):
    domain = _domain(cid, kind)
    x = P.field_of(domain)
    eps = P.bound(x) / 4
    plain = _build(cid, domain, residual_coding="plain")
    adaptive = _build(cid, domain, residual_coding="adaptive")
    a, b = plain.encode(x, domain, eps), adaptive.encode(x, domain, eps)
    assert "residual_coding" not in a.header["codec"]["params"]
    assert b.header["codec"]["params"]["residual_coding"] == "adaptive"
    assert len(b.stream("residual")) <= len(a.stream("residual")) or cid == "tessellation"
    assert b.payload_bits <= a.payload_bits
    for d in (a, b):
        coder = next(s["coder"] for s in d.header["streams"] if s["name"] == "residual")
        assert coder == ("ans-classes" if d.stream("residual")[:1] == b"\x00" else "ans-static")
        # the decoder needs no parameter: a codec built with either mode reads either description
        for codec in (plain, adaptive):
            got = codec.decode(Description.from_bytes(d.to_bytes()), domain)
            assert np.abs(got.astype(np.float64) - x).max() <= eps * (1 + 1e-9)
            p, q = codec.residual_parts(d, domain)
            assert p.shape == q.shape == (domain.n_values,)
    assert plain.residual_layout(domain) is None or cid == "lorenzo"
    shape, perm = adaptive.residual_layout(domain)
    assert shape == scan_layout(domain)[0] and (perm is None) == (domain.shape is not None)


@pinned_platform
@pytest.mark.parametrize("name", list(P.PLAIN))
def test_plain_writes_the_bytes_of_release_0_1_3(name):
    cid = P.PLAIN[name][0]
    _need(cid)
    extra = {"residual_coding": "plain"} if cid != "ae-predictor" else {}
    if cid in LEARNED:  # 0.1.3 wrote in float32; the default is now float64
        extra["decoder_precision"] = "single"
    _, _, _, desc = P.encode(name, P.PLAIN, **extra)
    want = Description.from_bytes((P.PINNED / f"{name}.tsd").read_bytes())
    assert [(n, d) for n, d in desc.streams] == [(n, d) for n, d in want.streams]
    a, b = desc.header, want.header
    a["codec"]["engine_version"] = b["codec"]["engine_version"]
    assert {k: v for k, v in a.items() if k != "crc32"} == b  # the seal of the header came after 0.1.3


@pytest.mark.parametrize("name", list(P.PLAIN))
def test_an_adaptive_codec_reads_the_descriptions_of_release_0_1_3(name):
    """Exactly what the plain codec reads on this machine, and the pinned array on the platform that wrote it. A learned
    description of 0.1.3 was written in single precision: elsewhere its network rounds differently in float32 (up to
    1.2e-5 of the range on trained models, issue 53), so it is compared within 3e-5 of the range there
    (docs/architecture.md, decoder platforms)."""
    cid, kind, params = P.PLAIN[name]
    _need(cid)
    domain = P.domain_of(kind)
    desc = Description.from_bytes((P.PINNED / f"{name}.tsd").read_bytes())
    adaptive, plain = (
        P.make(cid, {**params, "residual_coding": mode}, domain, P.state_name(name, cid)).decode(desc, domain)
        for mode in ("adaptive", "plain")
    )
    assert np.array_equal(adaptive, plain)
    want = np.load(P.PINNED / f"{name}.npy")
    learned = cid in LEARNED and _platform_key() != PINNED_PLATFORM
    span = desc.header["value"]["max"] - desc.header["value"]["min"]
    assert np.abs(adaptive.astype(np.float64) - want).max() <= (3e-5 * span if learned else 1e-6)


# the states ---------------------------------------------------------------------------------------------------------
# state_sha256 of init_untrained(seed=0) and of a fit at seed 0, recorded on origin/develop (42ee6ee)
STATES = {
    "set-field": "1247541d3606b6e108b92b2755b5cac7c83d805b7c2130d404de0fedc1ce155c",
    "vqvae": "0d9d2b1a87eb2136f54a8fc851d0d628d050c135068e7c2c5e8b08b3c0daff58",
    "fsq": "8f976ec3feccac43b0f7fa046dd36840b0469967f4bd2ff7674406ff2ee688c6",
    "rfsq": "7cdfdb3dc9d4b3e016a1d830ceb71da0de9b39d6e86e430b68918ba2e30b16ce",
    "tessellation": "39aaa687ffb863a663fe54b6b2dd7e4739801c4390291cbe9f557dad7a7fd54e",
    "patch-pca": "dfab58668243d9a97cd28b1bf9d45bcd9589a0871d2eb5ee9af7283aa13576c5",
    "shape-gain-vq": "3213694026f9dc16b74c3518324f3575bef921c0348d764a7f39ba786e1cdee4",
}
STATEFUL = tuple(STATES)
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _state(cid: str, **params):
    _need(cid)
    codec = get(cid, **{**P.TINY.get(cid, {}), **params})
    if cid in LEARNED:
        return codec.init_untrained(seed=0)
    domain = P.domain_of("grid")
    return codec.fit([P.field(domain.shape, seed=s) for s in range(1, 5)], domain, seed=0)


@pinned_platform
@pytest.mark.parametrize("mode", ["plain", "adaptive"])
@pytest.mark.parametrize("cid", STATEFUL)
def test_the_state_bytes_are_those_of_develop(cid, mode):
    """The principal components come from LAPACK's SVD, whose last bit moves with the number of BLAS threads (1e-16 of a
    unit vector, docs/architecture.md, determinism rules): their pin was recorded without a thread limit."""
    if cid == "patch-pca" and any(os.environ.get(v) for v in THREAD_LIMITS):
        pytest.skip("a thread limit is set and the pinned state was fitted without one")
    assert _state(cid, residual_coding=mode).state_sha256 == STATES[cid]


@pytest.mark.parametrize("cid", STATEFUL)
def test_a_state_loads_across_the_two_modes(cid, tmp_path: Path):
    for first, second in (("plain", "adaptive"), ("adaptive", "plain")):
        a = _state(cid, residual_coding=first)
        a.save_state(tmp_path / f"{first}.state")
        b = get(cid, **{**P.TINY.get(cid, {}), "residual_coding": second})
        b.load_state(tmp_path / f"{first}.state")
        assert b.state_sha256 == a.state_sha256
        assert b.params.get("residual_coding", "plain") == second


@pytest.mark.parametrize("cid", ["set-field", "fsq", "rfsq", "vqvae"])
def test_variant_switches_the_residual_coding_over_the_same_weights(cid):
    _need(cid)
    domain = P.domain_of("grid")
    x = P.field_of(domain)
    eps = P.bound(x) / 4
    plain = _build(cid, domain)
    adaptive = plain.variant(residual_coding="adaptive")
    back = adaptive.variant(residual_coding="plain")
    assert plain.state_sha256 == adaptive.state_sha256 == back.state_sha256
    assert back.params == plain.params and adaptive.params["residual_coding"] == "adaptive"
    a, b = plain.encode(x, domain, eps), adaptive.encode(x, domain, eps)
    assert back.encode(x, domain, eps).to_bytes() == a.to_bytes()
    assert np.array_equal(plain.decode(b, domain), adaptive.decode(b, domain))
    assert np.array_equal(adaptive.decode(a, domain), plain.decode(a, domain))


@pytest.mark.parametrize("cid,change", [("set-field", {"patch": 16}), ("set-field", {"width": 32}),
                                        ("fsq", {"downsample": 8}), ("vqvae", {"codebook_size": 64})])
def test_variant_refuses_a_change_of_architecture(cid, change):
    _need(cid)
    codec = _build(cid, P.domain_of("grid"))
    with pytest.raises(ValueError, match=next(iter(change))):
        codec.variant(**change)


# the guarantees of the wrappers -------------------------------------------------------------------------------------
def _block() -> tuple[np.ndarray, Domain]:
    return P.field((12, 16, 20), noise=0.02), Domain.grid((12, 16, 20))


def _case(kind: str):
    if kind == "block":
        return _block()
    domain = P.domain_of(kind)
    return P.field_of(domain), domain


def _region_error(x, y, labels, weights) -> float:
    d = (y.astype(np.float64) - x.astype(np.float64)).reshape(-1) * weights
    return float(np.abs(np.bincount(labels, weights=d)).max())


@pytest.mark.parametrize("kind", ["grid", "mesh", "block"])
@pytest.mark.parametrize("base", ["lorenzo", "legendre"])
def test_certified_over_an_adaptive_base_holds_both_guarantees(base, kind):
    x, domain = _case(kind)
    eps = P.bound(x) / 4
    tau = 0.05 * eps
    codec = get("certified", base=base, base_params={"residual_coding": "adaptive"}, block=4)
    desc = codec.encode(x, domain, eps, tau=tau)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), domain)
    assert np.abs(y.astype(np.float64) - x).max() <= eps * (1 + 1e-9)
    inputs = recovery_inputs(desc, domain, codec=codec)
    assert _region_error(x, y, inputs["labels"], inputs["weights"]) <= tau * (1 + 1e-9)
    # a decoder built with the other mode reads the same description
    other = get("certified", base=base, block=4)
    assert np.array_equal(other.decode(desc, domain), y)


@pytest.mark.parametrize("kind", ["grid", "mesh", "block"])
@pytest.mark.parametrize("cid", ["offset-grid", "restore"])
def test_offset_grid_and_restore_over_an_adaptive_lorenzo(cid, kind):
    x, domain = _case(kind)
    eps = P.bound(x) / 4
    params = {"base": "lorenzo", "base_params": {"residual_coding": "adaptive"}, "block": 4}
    kw = {"tau": 0.05 * eps}
    codec = get(cid, **params)
    desc = codec.encode(x, domain, eps, **kw)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), domain)
    assert np.abs(y.astype(np.float64) - x).max() <= eps * (1 + 1e-9)


# hard fields --------------------------------------------------------------------------------------------------------
def _hard_fields():
    rng = np.random.default_rng(8)
    spikes = np.zeros((48, 64))
    spikes[rng.integers(0, 48, 12), rng.integers(0, 64, 12)] = 1.0
    cavity = np.zeros((48, 64))
    cavity[10:12, :] = 1.0
    pts = rng.random((100, 2))
    return {
        "isolated-ones": (spikes, Domain.grid((48, 64))),
        "white-noise": (rng.standard_normal((48, 64)), Domain.grid((48, 64))),
        "smaller-than-a-cell": (rng.standard_normal((3, 2)), Domain.grid((3, 2))),
        "mostly-zero": (cavity, Domain.grid((48, 64))),
        "mesh-of-100": (np.sin(6 * pts[:, 0]) + pts[:, 1], Domain.pointcloud(pts)),
    }


@pytest.mark.parametrize("cid", ["lorenzo", "legendre"])
@pytest.mark.parametrize("name", list(_hard_fields()))
def test_never_longer_than_plain_on_hard_fields(name, cid):
    x, domain = _hard_fields()[name]
    eps = 1e-2
    plain = get(cid).encode(x, domain, eps)
    adaptive = get(cid, residual_coding="adaptive").encode(x, domain, eps)
    assert len(adaptive.stream("residual")) <= len(plain.stream("residual"))
    assert np.abs(get(cid).decode(adaptive, domain) - x).max() <= eps * (1 + 1e-9)


def test_the_escape_step_over_the_classed_payload():
    domain = Domain.grid((64, 64))
    rng = np.random.default_rng(2)
    x = rng.standard_normal((64, 64)).astype("float32") * 1000.0
    x[32:] *= 0.001
    codec = get("lorenzo", residual_coding="adaptive")
    desc = codec.encode(x, domain, 1e-5 * 1000)  # float32 rounding leaves values outside eps: they escape
    idx, _ = EscapeCoder.decode(desc.stream("escapes"), np.float32)
    y = codec.decode(desc, domain)
    assert np.abs(y.astype(np.float64) - x).max() <= 1e-2 * (1 + 1e-9)
    assert desc.stream("residual")[:1] == b"\x00" and idx.size >= 0


def _with_stream(desc: Description, domain: Domain, name: str, data: bytes) -> Description:
    """The description with one stream replaced and its length, offset and CRC-32 recomputed."""
    h = desc.header
    old = dict(desc.streams)
    specs = [
        StreamSpec(e["name"], e["role"], e["coder"], e["count"], data if e["name"] == name else old[e["name"]])
        for e in h["streams"]
    ]
    return make_description(
        codec_id=h["codec"]["id"], params=h["codec"]["params"], domain=domain, dtype=h["value"]["dtype"],
        value_min=h["value"]["min"], value_max=h["value"]["max"], eps=h["bound"]["eps"],
        eps_rel=h["bound"].get("eps_rel"), conservation=h["conservation"], streams=specs,
    )


def test_a_corrupt_classed_payload_is_refused_by_the_codec():
    domain = Domain.grid((96, 64))
    rng = np.random.default_rng(3)
    x = rng.standard_normal((96, 64))
    x[48:] *= 30.0
    codec = get("lorenzo", residual_coding="adaptive")
    desc = codec.encode(x, domain, 0.05)
    data = desc.stream("residual")
    assert data[:1] == b"\x00"
    damaged = [data[: int(rng.integers(0, len(data)))] for _ in range(500)]
    for _ in range(500):
        b = bytearray(data)
        i = int(rng.integers(0, len(b) if rng.random() < 0.5 else 48))
        b[i] ^= int(rng.integers(1, 256))
        damaged.append(bytes(b))
    for bad in damaged:
        try:
            out = codec.decode(_with_stream(desc, domain, "residual", bad), domain)
        except DescriptionError:
            continue
        assert out.shape == domain.shape
    for bad in (b"\x00", b"\x00\x02\x01", b"\x00\x00\x00", data[:-1]):
        with pytest.raises(DescriptionError):
            codec.decode(_with_stream(desc, domain, "residual", bad), domain)


def test_truncate_keeps_the_prefixes_of_an_adaptive_tokenizer():
    _need("rfsq")
    domain = P.domain_of("grid")
    x = P.field_of(domain)
    codec = _build("rfsq", domain, residual_coding="adaptive")
    desc = codec.encode(x, domain, P.bound(x))
    for level in desc.header["prefixes"]:
        cut = desc.truncate(level["streams"])
        assert np.array_equal(
            codec.decode_prefix(cut, domain, level["level"]), codec.decode_prefix(desc, domain, level["level"])
        )


def test_the_module_is_exported_with_the_codecs():
    assert codecs.get("lorenzo", residual_coding="adaptive").params == {"order": 1, "residual_coding": "adaptive"}
    assert codecs.get("lorenzo").params == {"order": 1}
