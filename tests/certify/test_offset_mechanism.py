"""The offset mechanism of ``certified``: the region integrals held by the offset of the base's quantizer."""
from __future__ import annotations

import copy

import numpy as np
import pytest
from field_helpers import resealed
from helpers import integral_errors, mesh_domain, region_weights

from teselado import offsets as O
from teselado.certify import recovery_inputs
from teselado.codecs import get
from teselado.codecs.base import Codec, EscapeCoder, register
from teselado.description import Description, DescriptionError, StreamSpec
from teselado.domain import Domain

PROJECTION_KEYS = ("beta", "anchor", "offsets", "target_prediction", "exact_regions", "anchor_base")


@register
class _NoGrid(Codec):
    """A base that stores the field raw: it has no residual grid."""

    id = "test-no-grid"

    def _encode(self, x, domain, eps):
        return [StreamSpec("residual", "residual", "raw", x.size, x.astype("<f8").tobytes())]

    def _decode(self, streams, domain, eps, dtype, params):
        return np.frombuffer(streams["residual"], dtype="<f8").astype(dtype).reshape(domain.shape)


def _field(dom, seed=2, dtype="float64", noise=0.01, level=0.0):
    rng = np.random.default_rng(seed)
    if dom.shape is None:
        p = dom.points()
        f = np.sin(5 * p[:, 0]) + p[:, 1] + noise * rng.standard_normal(dom.n_values)
    else:
        f = np.zeros(dom.shape)
        for k, g in enumerate(np.meshgrid(*[np.linspace(0, 1, n) for n in dom.shape], indexing="ij")):
            f += np.sin(2 * np.pi * (k + 1.5) * g)
        f += noise * rng.standard_normal(dom.shape)
    return (f + level).astype(dtype)


def _given(n):
    lab = np.arange(n) * 13 // n
    return np.random.default_rng(5).permutation(lab)


def _domains():
    rng = np.random.default_rng(5)
    return {
        "grid1": (Domain.grid((203,)), 16, None),
        "grid2": (Domain.grid((45, 37)), 8, None),
        "grid3": (Domain.grid((17, 14, 19), spacing=(0.5, 1.0, 2.0)), 4, None),
        "latlon": (Domain.latlon(np.linspace(-80, 80, 32), np.linspace(0, 357, 48)), 8, None),
        "mesh": (mesh_domain(), 4, None),
        "cloud": (Domain.pointcloud(rng.uniform(0, 1, (400, 3)), 10 ** rng.uniform(-2, 2, 400)), 4, None),
        "given": (Domain.grid((31, 33)), 8, _given(31 * 33)),
    }


def _setup(x, dom, block, labels=None, rel=1e-3, frac=0.01):
    eps = rel * float(x.max() - x.min())
    kind = "given" if labels is not None else "blocks"
    lab, n_regions, _, wk = region_weights(dom, kind, block, labels)
    return eps, frac * eps * float(wk.max()), lab, n_regions


def _names(desc):
    return [e["name"] for e in desc.header["streams"]]


def _check(x, y, dom, lab, n_regions, eps, tau):
    assert y.dtype == x.dtype and y.shape == x.shape
    assert np.abs(y.astype(np.float64) - x.astype(np.float64)).max() <= eps
    assert integral_errors(x, y, dom, lab, n_regions).max() <= tau


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", list(_domains()))
def test_the_default_over_lorenzo_takes_the_offsets_and_holds_both_guarantees(name, dtype):
    dom, block, labels = _domains()[name]
    x = _field(dom, dtype=dtype)
    eps, tau, lab, R = _setup(x, dom, block, labels)
    codec = get("certified", block=block, regions="given" if labels is not None else "blocks")
    desc = codec.encode(x, dom, eps, tau=tau, labels=labels)
    desc = Description.from_bytes(desc.to_bytes())
    p = desc.header["codec"]["params"]
    assert p["mechanism"] == "offset" and p["offset_choice"] == "rate" and p["offset_count"] > 1
    assert not set(PROJECTION_KEYS) & set(p)
    assert _names(desc) == ["base.residual", "base.escapes", "offsets"] and desc.stream("base.escapes") == b""
    entry = desc.header["streams"][-1]
    assert (entry["role"], entry["count"]) == ("side", R) and entry["coder"] in ("ans-static", "raw")
    _check(x, codec.decode(desc, dom, labels=labels), dom, lab, R, eps, tau)
    again = codec.encode(x, dom, eps, tau=tau, labels=labels)
    assert again.to_bytes() == desc.to_bytes()  # deterministic


@pytest.mark.parametrize("choice", ["rate", "smallest-error"])
@pytest.mark.parametrize("name", ["grid2", "mesh", "grid3"])
def test_the_guarantees_hold_when_the_decoder_prediction_is_perturbed(name, choice):
    dom, block, _ = _domains()[name]
    x = _field(dom)
    eps, tau, lab, R = _setup(x, dom, block)
    codec = get("certified", block=block, offset_choice=choice)
    desc = codec.encode(x, dom, eps, tau=tau)
    delta = desc.header["codec"]["params"]["delta"]
    stages = []
    for trial in range(4):
        g = np.random.default_rng(trial)

        def perturb(stage, a, g=g, trial=trial):
            stages.append(stage)
            return a + (delta * (1 if trial == 0 else -1) if trial < 2 else g.uniform(-delta, delta, a.shape))

        _check(x, codec.decode(desc, dom, _perturb=perturb), dom, lab, R, eps, tau)
    assert stages == ["p"] * 4


@pytest.mark.parametrize("rel", [1e-4, 1e-6])
def test_float32_with_a_large_level_against_its_range(rel):
    dom = Domain.grid((64, 64))
    x = _field(dom, dtype="float32", level=300.0)
    eps = rel * float(x.max() - x.min()) if rel > 1e-5 else 4e-5  # the float32 spacing near 300 is 3e-5
    lab, R, _, wk = region_weights(dom, "blocks", 8)
    tau = 0.01 * eps * float(wk.max())
    codec = get("certified", block=8)
    try:
        desc = codec.encode(x, dom, eps, tau=tau)
    except ValueError as exc:  # the bound leaves no room beyond the rounding to float32: refused, never violated
        assert "eps must exceed" in str(exc) or "tau" in str(exc)
        return
    _check(x, codec.decode(desc, dom), dom, lab, R, eps, tau)


@pytest.mark.parametrize("ulps", [300, 3000])
@pytest.mark.parametrize("level", [2.0**10, 2.0**30])
def test_bound_holds_near_a_power_of_two(level, ulps):
    """Values just below a power of two and eps a few hundred float spacings wide: the rounding of every sum of the
    decode counts, and the arithmetic guards have to cover it."""
    ulp = 2.0**-53 * level
    x = level * (1.0 - 2.0**-30) + ulp * 200.0 * np.random.default_rng(6).standard_normal((32, 32)).cumsum(axis=0)
    dom = Domain.grid(x.shape)
    eps = ulp * ulps
    tau = 0.5 * eps * 64
    codec = get("certified", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    assert desc.header["codec"]["params"]["mechanism"] == "offset"
    lab, R, _, _ = region_weights(dom, "blocks", 8)
    _check(x, codec.decode(desc, dom), dom, lab, R, eps, tau)


def test_one_offset_writes_no_stream():
    dom = Domain.grid((32, 32))
    x = _field(dom)
    eps = 1e-3 * float(x.max() - x.min())
    codec = get("certified", block=8)
    desc = codec.encode(x, dom, eps, tau=2 * eps * 64)
    assert desc.header["codec"]["params"]["offset_count"] == 1 and "offsets" not in _names(desc)
    lab, R, _, _ = region_weights(dom, "blocks", 8)
    _check(x, codec.decode(Description.from_bytes(desc.to_bytes()), dom), dom, lab, R, eps, 2 * eps * 64)


@pytest.mark.parametrize("case", ["one-region", "one-value-regions"])
def test_one_region_and_one_value_regions(case):
    dom = Domain.grid((12, 10))
    x = _field(dom)
    lab = np.zeros(120, dtype=np.int64) if case == "one-region" else np.arange(120)
    eps, tau, lab2, R = _setup(x, dom, 8, lab)
    codec = get("certified", regions="given")
    desc = codec.encode(x, dom, eps, tau=tau, labels=lab)
    assert desc.header["codec"]["params"]["mechanism"] == "offset"
    _check(x, codec.decode(desc, dom, labels=lab), dom, lab2, R, eps, tau)


def test_the_base_streams_other_than_the_residual_are_those_of_the_base_at_eps_q():
    dom = Domain.grid((48, 40))
    x = _field(dom)
    eps, tau, *_ = _setup(x, dom, 8)
    base = get("patch-pca", max_components=8).fit([_field(dom, seed=s) for s in range(3, 7)], dom, seed=0)
    codec = get("certified").with_base(base, block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    eps_q = recovery_inputs(desc, dom, codec=codec)["eps_q"]
    own = base.encode(x, dom, eps_q)
    for name, data in own.streams:
        if name not in ("residual", "escapes"):
            assert desc.stream("base." + name) == data
    assert [n for n in _names(desc) if n != "offsets"] == ["base." + n for n, _ in own.streams]
    assert _names(desc)[-1] == "offsets"


def test_offset_count_and_choice_parameters():
    p = get("certified").params
    assert (p["mechanism"], p["offset_count"], p["offset_choice"]) == ("auto", None, "rate")
    for bad in (0, -1, 2.5, "3", True):
        with pytest.raises(ValueError, match="offset_count"):
            get("certified", offset_count=bad)
    with pytest.raises(ValueError, match="offset_choice"):
        get("certified", offset_choice="cheapest")
    with pytest.raises(ValueError, match="mechanism"):
        get("certified", mechanism="offsets")


def test_a_given_count_is_used_and_a_count_that_is_too_small_is_refused():
    dom = Domain.grid((32, 32))
    x = _field(dom)
    eps, tau, lab, R = _setup(x, dom, 8)
    base = get("certified", block=8).encode(x, dom, eps, tau=tau)
    k = base.header["codec"]["params"]["offset_count"]
    more = get("certified", block=8, offset_count=2 * k).encode(x, dom, eps, tau=tau)
    assert more.header["codec"]["params"]["offset_count"] == 2 * k
    with pytest.raises(ValueError, match=rf"region \d+.*{k}"):
        get("certified", block=8, offset_count=2).encode(x, dom, eps, tau=tau)


def _projected(codec, x, dom, eps, tau):
    desc = codec.encode(x, dom, eps, tau=tau)
    p = desc.header["codec"]["params"]
    assert p["mechanism"] == "projection" and "offset_count" not in p and "offset_choice" not in p
    assert "targets" in _names(desc)
    return desc


def test_auto_takes_the_projection_where_the_offsets_cannot_run_or_were_not_asked():
    dom = Domain.grid((32, 32))
    x = _field(dom)
    eps, tau, *_ = _setup(x, dom, 8)
    for kw in ({"functionals": 3}, {"base": "test-no-grid"}, {"beta": 0.05}, {"anchor": "none"}, {"offsets": 1},
               {"mechanism": "projection"}):
        _projected(get("certified", block=8, **kw), x, dom, eps, tau)


def test_auto_takes_the_projection_above_4096_offsets():
    dom = Domain.grid((32, 32))
    x = _field(dom)
    eps = 1e-2 * float(x.max() - x.min())
    codec = get("certified", block=8, delta=0.0)
    _projected(codec, x, dom, eps, eps * 64 / 5000)


@pytest.mark.parametrize("kw, why", [
    ({"functionals": 3}, "functional"), ({"base": "test-no-grid"}, "residual grid"), ({"beta": 0.05}, "beta"),
    ({"anchor": "means"}, "anchor"), ({"offsets": 4}, "offsets"), ({"target_prediction": "base"}, "target_prediction"),
])
def test_offset_asked_where_it_cannot_run_is_refused(kw, why):
    with pytest.raises(ValueError, match=why):
        get("certified", mechanism="offset", **kw)


def test_the_decoder_refuses_auto_and_a_corrupt_header():
    dom = Domain.grid((32, 32))
    x = _field(dom)
    eps, tau, *_ = _setup(x, dom, 8)
    codec = get("certified", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    for changes, msg in (({"mechanism": "auto"}, "mechanism"), ({"offset_count": None}, "offset_count"),
                         ({"beta": 0.05}, "beta")):
        header = copy.deepcopy(desc.header)
        header["codec"]["params"].update(changes)
        with pytest.raises(DescriptionError, match=msg):
            codec.decode(resealed(header, desc.streams), dom)


@pytest.mark.parametrize("payload", ["index", "length", "missing"])
def test_the_decoder_refuses_a_corrupt_offsets_stream(payload):
    dom = Domain.grid((32, 32))
    x = _field(dom)
    eps, tau, *_ = _setup(x, dom, 8)
    codec = get("certified", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    k = desc.header["codec"]["params"]["offset_count"]
    header = copy.deepcopy(desc.header)
    streams = list(desc.streams)
    entry = header["streams"][-1]
    if payload == "missing":
        header["streams"], streams, header["prefixes"] = header["streams"][:-1], streams[:-1], []
        header["payload_bits"] -= 8 * entry["bytes"]
    else:
        data = O.pack_offsets(np.full(16, 2 ** (k - 1).bit_length() - 1), 2 ** (k - 1).bit_length())
        data = data if payload == "index" else data + b"\0"
        header["payload_bits"] += 8 * (len(data) - entry["bytes"])
        entry.update(coder="raw", bytes=len(data))
        entry.pop("crc32")
        streams[-1] = ("offsets", data)
    with pytest.raises(DescriptionError, match="offsets"):
        codec.decode(resealed(header, streams), dom)


def test_recovery_inputs_of_the_offset_mechanism_rebuild_the_values():
    dom = Domain.grid((40, 33))
    x = _field(dom, dtype="float32")
    eps, tau, lab, R = _setup(x, dom, 8)
    codec = get("certified", block=8)
    desc = Description.from_bytes(codec.encode(x, dom, eps, tau=tau).to_bytes())
    inp = recovery_inputs(desc, dom)
    assert set(inp) == {"mechanism", "prediction", "codes", "offsets", "offset_count", "step", "weights", "labels",
                        "expected_v", "eps_q", "delta", "tau"}
    assert inp["mechanism"] == "offset"
    assert inp["prediction"].dtype == inp["weights"].dtype == inp["expected_v"].dtype == np.float64
    assert inp["codes"].dtype == inp["offsets"].dtype == np.int64 and inp["labels"].dtype == np.int32
    assert inp["offsets"].shape == (R,) and inp["step"] == 2 * inp["eps_q"] and inp["tau"] == tau
    o = O.offset_table(inp["step"], inp["offset_count"])[inp["offsets"]][inp["labels"]]
    v = inp["prediction"] + (inp["step"] * inp["codes"] + o)
    assert np.array_equal(v, inp["expected_v"])
    assert np.array_equal(v.astype(x.dtype), codec.decode(desc, dom).reshape(-1))
    old = recovery_inputs(get("certified", block=8, mechanism="projection").encode(x, dom, eps, tau=tau), dom)
    assert old["mechanism"] == "projection" and {"v0", "box", "targets", "expected_lambda"} <= set(old)


def test_no_escapes_even_when_the_base_has_them():
    dom = Domain.grid((64, 64))
    x = _field(dom, dtype="float32", level=300.0)
    eps = 2e-4
    lab, R, _, wk = region_weights(dom, "blocks", 8)
    codec = get("certified", block=8)
    desc = codec.encode(x, dom, eps, tau=0.5 * eps * float(wk.max()))
    esc, _ = EscapeCoder.decode(desc.stream("base.escapes"), np.float32)
    assert esc.size == 0
