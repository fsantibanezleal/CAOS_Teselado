"""The bound-targeted tessellation codec (``tessellation``) and the full Tesela codec (``tesela``)."""
import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
import textwrap

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

import torch  # noqa: E402
from learned_cases import (  # noqa: E402
    PARAMS,
    eps_of,
    field_on,
    make_domain,
    max_ratio,
    train_fields,
)

import teselado.learned as learned  # noqa: E402
from teselado.certify import CertifiedCodec, project, recovery_inputs, regions_for  # noqa: E402
from teselado.codecs import NotApplicableError, get  # noqa: E402
from teselado.codecs.residual import code_residual, residual_codes  # noqa: E402
from teselado.description import Description, DescriptionError  # noqa: E402
from teselado.domain import Domain  # noqa: E402
from teselado.entropy import decode_ints  # noqa: E402
from teselado.learned.tessellation import ResidualSetField, TeselaCodec, TessellationCodec  # noqa: E402
from teselado.tessellate import CandidateTree, leaves_from_choices  # noqa: E402

KINDS = ("grid", "latlon", "mesh2d", "pointcloud")
# a tiny network and small patches keep the tests fast; the architecture differs from the defaults only in size
TINY = {"width": 32, "siren_width": 16, "p_max": 16, "p_min": 4, "l_max": 128, "l_min": 16}
WIDE = {**TINY, "p_max": 64, "p_min": 8, "l_max": 512, "l_min": 32}  # the default patch range, for the fixed-size study
LR = 2e-3


def _roundtrip(codec, domain, x, eps):
    desc = Description.from_bytes(codec.encode(x, domain, eps).to_bytes())
    return desc, codec.decode(desc, domain)


@functools.lru_cache(maxsize=None)
def trained_tess():
    """(codec, grid domain, record): tiny tessellation network trained once on smooth grid fields."""
    domain = make_domain("grid")
    codec = get("tessellation", **TINY)
    record = codec.fit(train_fields(8), domain, steps=250, batch=16, lr=LR, warmup=25, seed=0, eval_every=125)
    return codec, domain, record


def uneven_field(seed: int, n: int = 128) -> np.ndarray:
    """A smooth low-amplitude background with sharp fronts at random places (float32)."""
    rng = np.random.default_rng(900 + seed)
    yy, xx = np.mgrid[0:n, 0:n] / float(n)
    f = 0.25 * np.sin(2 * np.pi * (xx * rng.uniform(0.5, 1.5) + yy * rng.uniform(0.5, 1.5) + rng.uniform()))
    for _ in range(3):
        a = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(0.2, 0.8, size=2)
        d = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
        window = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 0.1**2))
        f = f + rng.uniform(0.8, 1.5) * np.tanh(d / rng.uniform(0.004, 0.012)) * window
    return f.astype(np.float32)


@functools.lru_cache(maxsize=None)
def trained_wide():
    domain = Domain.grid((128, 128))
    codec = get("tessellation", **WIDE)
    fields = [uneven_field(s) for s in range(8)]
    codec.fit(fields, domain, steps=200, batch=16, lr=LR, warmup=20, seed=0, eval_every=100)
    return codec, domain


def forced(levels: int = 3) -> TessellationCodec:
    """The trained codec with every leaf storing ``levels`` quantizers: a network this small barely beats the patch
    mean, so the adaptive choice stores none; the prefixes are exercised through the ablation switch."""
    return trained_tess()[0].variant(adapt_levels=False, fixed_levels=levels)


def _fresh(seed=0, **kw):
    return get("tessellation", **{**TINY, **kw}).init_untrained(seed=seed)


# the bound -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("state", ["untrained", "trained"])
def test_tessellation_bound_holds(kind, state):
    codec = _fresh() if state == "untrained" else trained_tess()[0]
    dom = make_domain(kind)
    for seed, stress in ((80, True), (81, False)):
        x = field_on(dom, seed=seed, stress=stress, dtype="float32" if seed == 80 else "float64")
        eps = eps_of(x, 0.01)
        desc, dec = _roundtrip(codec, dom, x, eps)
        assert dec.dtype == x.dtype and dec.shape == x.shape
        assert max_ratio(dec, x, eps) <= 1.0, (kind, state, stress)
        assert desc.header["codec"]["id"] == "tessellation"


@pytest.mark.parametrize(
    "shape", [(384, 128), (100, 37), (37, 100), (5, 5), (3, 20), (64, 32)]
)
def test_field_shapes_that_are_not_multiples_of_the_patch_size(shape):
    codec = trained_tess()[0].variant(p_max=64, p_min=8)
    dom = Domain.latlon(np.linspace(-80, 80, shape[0]), np.linspace(0, 355, shape[1])) if shape == (64, 32) \
        else Domain.grid(shape)
    x = field_on(Domain.grid(shape), seed=82, stress=True).reshape(shape)
    eps = eps_of(x, 0.01)
    _, dec = _roundtrip(codec, dom, x, eps)
    assert max_ratio(dec, x, eps) <= 1.0


def test_constant_fields_are_flat_leaves_without_symbols():
    codec = trained_tess()[0]
    dom = Domain.grid((37, 34))
    x = np.full((37, 34), 3.25, dtype=np.float32)
    desc, dec = _roundtrip(codec, dom, x, 0.05)
    assert max_ratio(dec, x, 0.05) <= 1.0
    names = [n for n, _ in desc.streams]
    assert names == ["tree", "levels", "means", "gains", "bounds", "residual", "escapes"]
    info = codec.inspect(desc, dom)
    assert (info["levels"] == 0).all()
    assert [p["level"] for p in desc.header["prefixes"]] == [0]
    assert desc.header["prefixes"][0]["streams"] == 5
    assert np.abs(codec.decode_prefix(desc, dom, 0) - x).max() <= desc.header["prefixes"][0]["bound"]


def test_untrained_network_still_bounded_on_a_stress_field():
    for seed in (0, 1):
        codec = _fresh(seed)
        dom = make_domain("grid")
        x = field_on(dom, seed=60 + seed, stress=True)
        eps = eps_of(x, 0.005)
        _, dec = _roundtrip(codec, dom, x, eps)
        assert max_ratio(dec, x, eps) <= 1.0


# prefixes -------------------------------------------------------------------------------------------------------------
def _leaf_ratios(desc, codec, dom, x):
    """(certified / measured per leaf and prefix, measured <= certified for every value, number of prefixes)."""
    info = codec.inspect(desc, dom)
    lab = info["value_leaf"]
    ratios = []
    q_n = len(desc.header["prefixes"])
    for q in range(q_n):
        dec = codec.decode_prefix(desc, dom, q)
        bound = codec.prefix_bounds(desc, dom, q)
        err = np.abs(x.astype(np.float64) - dec)
        assert (err <= bound).all(), f"prefix {q}: a value is outside its certified bound"
        meas = np.zeros(info["levels"].size)
        np.maximum.at(meas, lab.reshape(-1), err.reshape(-1))
        cert = info["bounds"][:, q]
        ok = meas > 0
        ratios.extend((cert[ok] / meas[ok]).tolist())
    return np.asarray(ratios), q_n


def test_prefix_bounds_hold_and_are_tight():
    codec, dom = forced(3), trained_tess()[1]
    ratios = []
    for seed in range(40, 44):
        x = field_on(dom, seed=seed)
        eps = eps_of(x, 0.002)
        desc = Description.from_bytes(codec.encode(x, dom, eps).to_bytes())
        r, q_n = _leaf_ratios(desc, codec, dom, x)
        assert q_n == 3
        ratios.extend(r.tolist())
        for p in desc.header["prefixes"]:  # the header bound is the maximum over leaves (and never increases)
            assert np.abs(x - codec.decode_prefix(desc, dom, p["level"])).max() <= p["bound"]
    ratios = np.asarray(ratios)
    assert ratios.min() >= 1.0
    assert np.median(ratios) <= 1.25, np.median(ratios)
    print(f"certified/measured over leaves and prefixes: median {np.median(ratios):.4f}, max {ratios.max():.4f}")


def test_prefix_bounds_hold_under_decoder_perturbation():
    codec, dom = forced(3), trained_tess()[1]
    x = field_on(dom, seed=45, stress=True)
    eps = eps_of(x, 0.002)
    desc = Description.from_bytes(codec.encode(x, dom, eps).to_bytes())
    span = float(x.max() - x.min())
    rng = np.random.default_rng(0)
    codec._perturb = lambda p: p + rng.uniform(-1e-7 * span, 1e-7 * span, size=p.shape)
    try:
        for q in range(len(desc.header["prefixes"])):
            dec = codec.decode_prefix(desc, dom, q)
            assert (np.abs(x - dec) <= codec.prefix_bounds(desc, dom, q)).all()
    finally:
        codec._perturb = None


def test_truncated_description_decodes_its_prefixes():
    codec, dom = forced(3), trained_tess()[1]
    x = field_on(dom, seed=46)
    desc = Description.from_bytes(codec.encode(x, dom, eps_of(x, 0.002)).to_bytes())
    names = [n for n, _ in desc.streams]
    assert names[:5] == ["tree", "levels", "means", "gains", "bounds"] and names[-2:] == ["residual", "escapes"]
    for p in desc.header["prefixes"]:
        assert names[p["streams"] - 1] == f"symbols.q{p['level']}"
        assert p["bits"] == 8 * sum(len(d) for _, d in desc.streams[: p["streams"]])
        short = Description.from_bytes(desc.truncate(p["streams"]).to_bytes())
        assert np.array_equal(codec.decode_prefix(short, dom, p["level"]), codec.decode_prefix(desc, dom, p["level"]))
        assert np.array_equal(codec.prefix_bounds(short, dom, p["level"]), codec.prefix_bounds(desc, dom, p["level"]))
        with pytest.raises(DescriptionError, match=names[p["streams"]]):
            codec.decode(short, dom)
    cut = Description.from_bytes(desc.truncate(len(desc.streams) - 2).to_bytes())  # everything but residual, escapes
    with pytest.raises(DescriptionError, match="residual"):
        codec.decode(cut, dom)
    with pytest.raises(DescriptionError):
        codec.decode_prefix(desc.truncate(3), dom, 0)  # the prefix needs more streams than the description has


def test_decode_prefix_reads_only_the_leading_streams():
    codec, dom = forced(3), trained_tess()[1]
    x = field_on(dom, seed=47)
    desc = codec.encode(x, dom, eps_of(x, 0.002))
    p = desc.header["prefixes"][0]
    ref = codec.decode_prefix(desc, dom, p["level"])
    streams = [(n, d if i < p["streams"] else bytes(len(d))) for i, (n, d) in enumerate(desc.streams)]
    assert np.array_equal(codec.decode_prefix(Description(desc.header, streams), dom, p["level"]), ref)
    with pytest.raises(DescriptionError):
        codec.decode_prefix(desc, dom, 99)
    with pytest.raises(DescriptionError, match="not progressive"):
        get("lorenzo").decode_prefix(desc, dom, 0)
    other = _fresh(2).variant(adapt_levels=False, fixed_levels=3)
    with pytest.raises(DescriptionError, match="state"):
        other.decode_prefix(desc, dom, 0)


# the pruning minimises the coded bits ---------------------------------------------------------------------------------
SEEDS = (20, 21, 22) if os.environ.get("TESELADO_SLOW_TESTS") else (20,)  # three fields locally, one in the CI job


def test_pruning_minimizes_coded_bits():
    codec, dom = trained_wide()
    codec = codec.variant(residual_coding="plain")  # the pruning estimate models one table over the codes
    ratios = []
    for seed in SEEDS:
        x = uneven_field(seed)
        eps = 1e-3 * float(x.max() - x.min())
        adaptive = codec.encode(x, dom, eps)
        best = None
        for patch in (8, 16, 32, 64):
            for level in range(5):
                fixed = codec.variant(adapt_tree=False, fixed_patch=patch, adapt_levels=False, fixed_levels=level)
                bits = fixed.encode(x, dom, eps).payload_bits
                best = (bits, patch, level) if best is None or bits < best[0] else best
        ratios.append(adaptive.payload_bits / best[0])
        print(f"seed {seed}: adaptive {adaptive.payload_bits} bits, best fixed {best} -> {ratios[-1]:.4f}")
        assert adaptive.payload_bits <= 1.01 * best[0], (seed, adaptive.payload_bits, best)
        _, record = codec.encode_with_record(x, dom, eps)
        est, act = record["estimate_bits"], record["actual_bits"]
        print(f"seed {seed}: estimated J* {est:.0f} bits, actual {act} bits ({est / act:.4f})")
        assert abs(est - act) <= 0.15 * act


def test_residual_codes_match_code_residual():
    rng = np.random.default_rng(0)
    u = rng.normal(size=(7, 9))
    p = u + rng.normal(scale=0.3, size=u.shape)
    for eps in (0.01, 0.1, 0.5):
        codes = residual_codes(u, p, eps)
        stream = code_residual(u, p, eps)[0]
        assert codes.dtype == np.int64 and codes.shape == (u.size,)
        assert np.array_equal(decode_ints(stream.data, stream.count), codes)
    with pytest.raises(ValueError):
        residual_codes(u, p[:3], 0.1)
    codec, dom, _ = trained_tess()
    x = field_on(dom, seed=48)
    desc = codec.variant(residual_coding="plain").encode(x, dom, eps_of(x, 0.01))
    res = decode_ints(desc.stream("residual"), x.size)
    assert res.size == x.size


# the full Tesela codec ------------------------------------------------------------------------------------------------
def _tesela(**kw):
    base = forced(2)
    return TeselaCodec.with_base(base, **kw), base


def _integral_errors(x, y, dom, block=16):
    labels, n = regions_for(dom, "blocks", block)
    w = dom.weights()
    return np.abs(np.bincount(labels, weights=w * (y.astype(np.float64) - x.astype(np.float64)).reshape(-1),
                              minlength=n))


@pytest.mark.parametrize("anchor", ["none", "means", "auto"])
def test_full_codec_bound_and_integrals(anchor):
    codec, base = _tesela(anchor=anchor, beta=0.05)
    dom = make_domain("grid")
    x = field_on(dom, seed=90, stress=True)
    eps = eps_of(x, 0.02)
    tau = 0.5 * eps
    desc = Description.from_bytes(codec.encode(x, dom, eps, tau=tau).to_bytes())
    y = codec.decode(desc, dom)
    assert max_ratio(y, x, eps) <= 1.0
    assert (_integral_errors(x, y, dom) <= tau).all()
    h = desc.header
    assert h["codec"]["id"] == "tesela" and h["codec"]["params"]["base"] == "tessellation"
    lead = 1 if h["codec"]["params"]["anchor"] == "means" else 0
    names = [n for n, _ in desc.streams]
    assert names[lead : lead + 5] == ["base.tree", "base.levels", "base.means", "base.gains", "base.bounds"]
    assert h["prefixes"], "the header carries the base prefixes"
    for p in h["prefixes"]:
        dec = codec.decode_prefix(desc, dom, p["level"])
        assert float(np.abs(dec - x.astype(np.float64)).max()) <= p["bound"]


def test_full_codec_defaults_and_registration():
    codec = get("tesela")
    p = codec.params
    assert p["base"] == "tessellation" and p["regions"] == "blocks" and p["block"] == 16
    assert p["functionals"] == 1 and p["beta"] == "auto" and p["anchor"] == "auto"
    with pytest.raises(ValueError, match="tessellation"):
        get("tesela", base="lorenzo")
    assert learned.TeselaCodec is TeselaCodec and learned.TessellationCodec is TessellationCodec
    assert isinstance(codec, CertifiedCodec)


def test_certified_prefix_with_anchor():
    codec, base = _tesela(anchor="means", beta=0.05)
    dom = make_domain("grid")
    x = field_on(dom, seed=91)
    eps = eps_of(x, 0.02)
    desc = Description.from_bytes(codec.encode(x, dom, eps, tau=0.5 * eps).to_bytes())
    assert desc.header["codec"]["params"]["anchor"] == "means" and desc.streams[0][0] == "anchor"
    assert desc.header["prefixes"]
    for p in desc.header["prefixes"]:
        assert desc.streams[p["streams"] - 1][0] == f"base.symbols.q{p['level']}"
        short = Description.from_bytes(desc.truncate(p["streams"]).to_bytes())
        dec = codec.decode_prefix(short, dom, p["level"])
        assert np.array_equal(dec, codec.decode_prefix(desc, dom, p["level"]))
        assert float(np.abs(dec - x.astype(np.float64)).max()) <= p["bound"]
        bound = codec.prefix_bounds(short, dom, p["level"])
        assert (np.abs(dec - x.astype(np.float64)) <= bound).all()
        assert p["bound"] >= float(bound.max()) * (1 - 1e-12)


def test_recovery_inputs_of_a_tesela_description():
    codec, base = _tesela(anchor="none", beta=0.05)
    dom = make_domain("grid")
    x = field_on(dom, seed=92, stress=True)
    eps = eps_of(x, 0.02)
    desc = codec.encode(x, dom, eps, tau=0.5 * eps)
    inp = recovery_inputs(desc, dom, codec=codec)
    labels, n = regions_for(dom, "blocks", 16)
    v, lam, iters = project(inp["v0"], inp["weights"], inp["labels"], n, inp["targets"], inp["box"], 1)
    assert np.array_equal(v, inp["expected_v"]) and iters == inp["iterations"]
    assert np.array_equal(np.asarray(v, dtype=np.float32).reshape(x.shape), codec.decode(desc, dom))
    with pytest.raises(DescriptionError):
        recovery_inputs(get("lorenzo").encode(x, dom, eps), dom)
    other = TeselaCodec.with_base(_fresh(3), anchor="none", beta=0.05)
    with pytest.raises(DescriptionError, match="state"):
        recovery_inputs(desc, dom, codec=other)


# inspection and the record --------------------------------------------------------------------------------------------
def test_inspect_and_record():
    codec, dom, _ = trained_tess()
    codec = codec.variant(residual_coding="plain")
    x = field_on(dom, seed=49, stress=True)
    eps = eps_of(x, 0.004)
    desc, record = codec.encode_with_record(x, dom, eps)
    info = codec.inspect(desc, dom)
    n_leaves = info["levels"].size
    assert info["value_leaf"].shape == (x.size,) and info["value_leaf"].max() == n_leaves - 1
    assert info["leaf_level"].shape == info["leaf_key"].shape == (n_leaves,)
    for k in ("m_hat", "g_hat"):
        assert info[k].shape == (n_leaves,)
    assert info["bounds"].shape == (n_leaves, len(desc.header["prefixes"]))
    for q, p in enumerate(desc.header["prefixes"]):
        assert info["bounds"][:, q].max() <= p["bound"] * (1 + 1e-12)
    names = [str(n) for n in info["stream_names"]]
    for i, name in enumerate(names):
        ideal = info[f"ideal_bits.{name}"]
        assert ideal.shape == (n_leaves,) and (ideal >= 0).all()
        slack = 0.01 * ideal.sum() + 64
        assert abs(info["stream_bits"][i] - info["table_bits"][i] - ideal.sum()) <= slack, name
    # the record's choices rebuild the coded tree
    tree = CandidateTree.for_domain(dom, p_max=TINY["p_max"], p_min=TINY["p_min"])
    last = record["iterations"][-1]
    split = np.zeros(tree.n_nodes, dtype=bool)
    split[last["node"]] = last["split"]
    leaves = leaves_from_choices(tree, split)
    assert leaves.size == n_leaves
    assert np.array_equal(
        np.stack([tree.depth[leaves], tree.key[leaves]]), np.stack([info["leaf_level"], info["leaf_key"]])
    )
    assert len(record["iterations"]) == 2
    for it in record["iterations"]:
        n_dec = len(it["node"])
        assert it["j_leaf"].shape == (n_dec, 5) and it["j_split"].shape == (n_dec,) and it["split"].shape == (n_dec,)
        assert it["descriptor"].shape[0] == n_dec
    assert record["actual_bits"] == sum(
        8 * len(d) for n, d in desc.streams if n != "escapes"
    )


def test_inspect_on_a_kdtree_domain():
    codec, _, _ = trained_tess()
    dom = make_domain("pointcloud")
    x = field_on(dom, seed=50)
    desc = codec.encode(x, dom, eps_of(x, 0.005))
    info = codec.inspect(desc, dom)
    assert "leaf_node" in info and info["leaf_node"].shape == info["levels"].shape
    assert np.bincount(info["value_leaf"]).sum() == x.size


def test_ablation_switches_stay_valid():
    codec, dom, _ = trained_tess()
    x = field_on(dom, seed=51, stress=True)
    eps = eps_of(x, 0.005)
    fixed_tree = codec.variant(adapt_tree=False, fixed_patch=8)
    desc, dec = _roundtrip(fixed_tree, dom, x, eps)
    assert max_ratio(dec, x, eps) <= 1.0
    info = fixed_tree.inspect(desc, dom)
    assert set(info["leaf_level"].tolist()) == {int(info["leaf_level"][0])}  # one depth: a uniform tessellation
    assert desc.header["codec"]["params"]["fixed_patch"] == 8
    fixed_levels = codec.variant(adapt_levels=False, fixed_levels=2)
    desc2, dec2 = _roundtrip(fixed_levels, dom, x, eps)
    assert max_ratio(dec2, x, eps) <= 1.0
    assert set(fixed_levels.inspect(desc2, dom)["levels"].tolist()) == {2}
    both = codec.variant(adapt_tree=False, fixed_patch=16, adapt_levels=False, fixed_levels=0)
    desc3, dec3 = _roundtrip(both, dom, x, eps)
    assert max_ratio(dec3, x, eps) <= 1.0
    assert [n for n, _ in desc3.streams if n.startswith("symbols")] == []
    mesh = make_domain("mesh2d")
    xm = field_on(mesh, seed=52)
    kd = codec.variant(adapt_tree=False, fixed_patch=32)
    d4, y4 = _roundtrip(kd, mesh, xm, eps_of(xm, 0.01))
    assert max_ratio(y4, xm, eps_of(xm, 0.01)) <= 1.0
    assert np.bincount(kd.inspect(d4, mesh)["value_leaf"]).max() <= 32
    with pytest.raises(ValueError, match="fixed_levels"):
        get("tessellation", **TINY, adapt_levels=False)
    with pytest.raises(ValueError):
        get("tessellation", **TINY, fixed_levels=9)
    with pytest.raises(ValueError):
        get("tessellation", p_max=48)
    with pytest.raises(ValueError):
        get("tessellation", p_max=4, p_min=8)


# contract -----------------------------------------------------------------------------------------------------------
def test_headers_validate_against_the_schema():
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(Description.header_schema())
    codec, _, _ = trained_tess()
    tes, _ = _tesela(anchor="auto", beta=0.05)
    seen = set()
    for kind in KINDS:
        dom = make_domain(kind)
        x = field_on(dom, seed=53, dtype="float32" if kind == "latlon" else "float64", stress=True)
        eps = eps_of(x, 0.01)
        descs = [codec.encode(x, dom, eps)]
        if kind == "grid":
            descs.append(tes.encode(x, dom, eps, tau=0.5 * eps))
        for desc in descs:
            validator.validate(desc.header)
            back = Description.from_bytes(desc.to_bytes())
            validator.validate(back.header)
            Description.check_header(back.header)
            h = back.header
            assert h["payload_bits"] == 8 * sum(s["bytes"] for s in h["streams"])
            assert all(s["crc32"] is not None for s in h["streams"])
            json.dumps(h)
            seen.add(h["codec"]["id"])
            if h["codec"]["id"] == "tessellation":
                prm = h["codec"]["params"]
                assert prm["state_sha256"] == codec.state_sha256 and prm["iterations"] == 2
                assert prm["n_quantizers"] == 4 and prm["fsq_levels"] == [8, 8, 8, 5, 5, 5]
                assert prm["architecture"] == "residual-set-field" and prm["prefix_delta"] > 0
                keys = ("p_max", "p_min") if kind in ("grid", "latlon") else ("l_max", "l_min")
                assert all(k in prm for k in keys)
                other = ("l_max", "l_min") if kind in ("grid", "latlon") else ("p_max", "p_min")
                assert not any(k in prm for k in other)
                pre = h["prefixes"]
                assert [p["level"] for p in pre] == list(range(len(pre)))
                assert all(a["bound"] >= b["bound"] for a, b in zip(pre, pre[1:]))
    assert seen == {"tessellation", "tesela"}


def test_prefix_delta_is_recorded_as_a_millionth_of_the_range():
    codec, dom, _ = trained_tess()
    x = field_on(dom, seed=54)
    desc = codec.encode(x, dom, eps_of(x, 0.01))
    assert desc.header["codec"]["params"]["prefix_delta"] == pytest.approx(1e-6 * float(x.max() - x.min()))


def test_state_refusal():
    dom = make_domain("grid")
    x = field_on(dom, seed=61)
    eps = eps_of(x)
    a, b = _fresh(0), _fresh(1)
    assert a.state_sha256 != b.state_sha256
    desc = a.encode(x, dom, eps)
    with pytest.raises(DescriptionError) as exc:
        b.decode(desc, dom)
    assert a.state_sha256 in str(exc.value) and b.state_sha256 in str(exc.value)
    with pytest.raises(DescriptionError) as exc2:
        b.decode_prefix(desc, dom, 0)
    assert a.state_sha256 in str(exc2.value)
    bare = get("tessellation", **TINY)
    assert bare.state_sha256 is None
    for call in (lambda: bare.encode(x, dom, eps), lambda: bare.decode(desc, dom)):
        with pytest.raises(RuntimeError, match="no state"):
            call()


def test_determinism_and_state_file_round_trip(tmp_path):
    codec, dom, _ = trained_tess()
    x = field_on(dom, seed=63, stress=True)
    eps = eps_of(x, 0.01)
    flag = torch.are_deterministic_algorithms_enabled()
    n_threads = torch.get_num_threads()
    one = codec.encode(x, dom, eps).to_bytes()
    torch.set_num_threads(max(2, n_threads))
    try:
        two = codec.encode(x, dom, eps).to_bytes()
        d1 = codec.decode(Description.from_bytes(one), dom)
        d2 = codec.decode(Description.from_bytes(two), dom)
    finally:
        torch.set_num_threads(n_threads)
    assert one == two and np.array_equal(d1, d2)
    assert torch.get_num_threads() == n_threads and torch.are_deterministic_algorithms_enabled() == flag
    assert codec.bit_exact_decode is False
    path = tmp_path / "tessellation.state"
    codec.save_state(path)
    other = get("tessellation", **TINY)
    other.load_state(path)
    assert other.state_sha256 == codec.state_sha256
    assert other.encode(x, dom, eps).to_bytes() == one
    flagged = other.variant(adapt_tree=False, fixed_patch=8)  # encode-time switches do not change the state
    assert flagged.state_sha256 == codec.state_sha256
    wrong = get("tessellation", **{**TINY, "width": 40})
    with pytest.raises(ValueError, match="width"):
        wrong.load_state(path)


def test_training_record_and_checkpoint(tmp_path):
    codec, dom, rec = trained_tess()
    assert rec["val_source"] == "holdout" and rec["steps"] == 250 and np.isfinite(rec["val_rel_l2"])
    per = rec["val_rel_l2_prefix"]
    assert len(per) == 4 and all(np.isfinite(v) for v in per)
    assert per[-1] == pytest.approx(rec["val_rel_l2"])
    assert per[-1] <= per[0] * 1.05  # more quantizers do not reconstruct worse
    ck = learned.save_checkpoint(codec, tmp_path / "t.pt")
    assert ck.architecture["name"] == "tessellation"
    assert ck.architecture["params"]["architecture"] == "residual-set-field"
    again = learned.load_checkpoint(tmp_path / "t.pt", ck.sha256, ck.bytes)
    assert again.state_sha256 == codec.state_sha256 and isinstance(again, TessellationCodec)
    x = field_on(dom, seed=55)
    again = again.variant(**{k: v for k, v in TINY.items() if k not in ("width", "siren_width")})  # encode-time range
    assert again.encode(x, dom, eps_of(x)).to_bytes() == codec.encode(x, dom, eps_of(x)).to_bytes()


def test_fit_is_deterministic_for_a_seed():
    dom = make_domain("grid")
    fields = train_fields(5)
    a = get("tessellation", **TINY)
    b = get("tessellation", **TINY)
    a.fit(fields, dom, steps=30, batch=8, lr=LR, warmup=5, seed=3, eval_every=15)
    b.fit(fields, dom, steps=30, batch=8, lr=LR, warmup=5, seed=3, eval_every=15)
    assert a.state_sha256 == b.state_sha256


def test_fit_runs_on_a_mesh_and_a_point_cloud():
    for kind in ("mesh2d", "pointcloud"):
        dom = make_domain(kind)
        fields = [field_on(dom, seed=s) for s in range(4)]
        codec = get("tessellation", **TINY)
        rec = codec.fit(fields, dom, steps=20, batch=8, lr=LR, warmup=4, seed=0, eval_every=10)
        assert np.isfinite(rec["val_rel_l2"])
        x = field_on(dom, seed=9)
        eps = eps_of(x, 0.01)
        _, dec = _roundtrip(codec, dom, x, eps)
        assert max_ratio(dec, x, eps) <= 1.0


def test_not_applicable_domains():
    codec = _fresh()
    for kind in ("grid3", "pointcloud3d"):
        dom = make_domain(kind)
        x = field_on(dom, seed=1) if kind == "grid3" else np.zeros(dom.n_values, dtype=np.float32)
        with pytest.raises(NotApplicableError):
            codec.encode(x, dom, 0.1)
        with pytest.raises(NotApplicableError):
            codec.fit([x], dom, steps=1)


# the platform the byte pins below were recorded on; torch rounds differently elsewhere and the learned codecs are
# not bit exact across platforms, so the pins are checked there only (TESELADO_TEST_PLATFORM_KEY overrides the key
# read on this machine, a test helper to prove the guard skips)
PIN_PLATFORM = ("win32", "AMD64", "2.16.0+cpu")


def _platform_key() -> tuple:
    forced = os.environ.get("TESELADO_TEST_PLATFORM_KEY")
    return tuple(forced.split("|")) if forced else (sys.platform, platform.machine(), torch.__version__)


PIN_ENGINE_VERSION = "0.1.0"  # the engine version in the header when the golden hashes were recorded


def test_set_field_bytes_unchanged():
    """Descriptions of the set-field codec are byte-identical to those written before ``nets.py`` gained the shared
    set encoder and FiLM decoder (hashes recorded on the engine at the merge of the anchor unit, an untrained state).

    The header records the engine version, which every release changes, so the hash is taken with the version the pin
    was recorded under (0.1.0): the pin checks the codec's bytes, not the release number."""
    if _platform_key() != PIN_PLATFORM:
        pytest.skip(f"the byte pin was recorded on {PIN_PLATFORM}: it is platform-specific (rounding of torch)")
    golden = {
        "grid": "2dea20307da87989baffe04e62d4ebcd22eb21a0d71dd2520527e3919aeb1177",
        "mesh2d": "1bfe17964d6f218e0e30e89150acb0867a10db216b21c57e22092104c20d2080",
    }
    for kind, want in golden.items():
        dom = make_domain(kind)
        x = field_on(dom, seed=70, stress=True)
        codec = get("set-field", decoder_precision="single", **PARAMS["set-field"])  # the earlier releases' bytes
        codec.init_untrained(lo=-3.0, hi=5.0, seed=0)
        desc = codec.encode(x, dom, eps_of(x, 0.01))
        desc.header["codec"]["engine_version"] = PIN_ENGINE_VERSION
        del desc.header["crc32"]  # the pinned bytes predate the seal of the header
        got = hashlib.sha256(desc.to_bytes()).hexdigest()
        assert got == want, kind


def test_the_shared_set_networks_are_the_set_field_networks():
    """SetEncoder and FilmSiren at their defaults compute what the set-field network computes with the same weights."""
    from teselado.learned.nets import FilmSiren, SetEncoder
    from teselado.learned.setfield import SetFieldNet

    torch.manual_seed(0)
    ref = SetFieldNet(32, 16)
    enc, dec = SetEncoder(32), FilmSiren(16)
    sd = ref.state_dict()
    enc.load_state_dict({k: v for k, v in sd.items() if k.split(".")[0] in ("b_enc", "mlp", "norm", "head")})
    dec.load_state_dict({k: v for k, v in sd.items() if k.split(".")[0] in ("b_dec", "layers", "films", "out")})
    g = torch.Generator().manual_seed(1)
    coords = torch.rand(3, 20, 2, generator=g) * 2 - 1
    vals = torch.randn(3, 20, generator=g)
    mask = torch.rand(3, 20, generator=g) > 0.2
    z = ref.encode(coords, vals, mask)
    assert torch.equal(enc(coords, vals, mask), z)
    zq, _ = ref.quantize(z)
    assert torch.equal(dec(zq, coords), ref.decode(zq, coords))


def test_residual_set_field_prefixes_and_scale_conditioning():
    torch.manual_seed(0)
    net = ResidualSetField(width=32, siren_width=16)
    g = torch.Generator().manual_seed(2)
    coords = torch.rand(4, 30, 2, generator=g) * 2 - 1
    vals = torch.rand(4, 30, generator=g) * 2 - 1
    mask = torch.ones(4, 30, dtype=torch.bool)
    s = torch.tensor([[-0.5], [0.0], [0.5], [1.0]])
    z = net.encoder(coords, vals, mask, s)
    parts, idx = net.quantize(z)
    assert parts.shape == (4, 4, 6) and idx.shape == (4, 4, 6)  # (quantizers, batch, dim) and digits (batch, Q, dim)
    again = net.parts_from_digits(idx)
    assert torch.equal(again, parts.detach())
    y = net.decode_all(parts, s, coords)
    assert y.shape == (4, 4, 30)
    other = net.decode_all(parts, s + 0.3, coords)
    assert not torch.equal(y, other), "the patch scale must condition the decoder"
    # the first quantizer alone and the sum of all four are different prefixes of the same code
    assert not torch.equal(y[0], y[3])


# imports and memory ---------------------------------------------------------------------------------------------------
def test_core_imports_without_torch():
    code = textwrap.dedent(
        """
        import sys
        sys.modules["torch"] = None
        import teselado, teselado.codecs, teselado.tessellate
        from teselado.codecs import available
        loaded = {m.split(".")[0] for m in sys.modules if sys.modules[m] is not None}
        assert "torch" not in loaded, "torch was imported"
        assert not {"tessellation", "tesela"} & set(available()), available()
        try:
            import teselado.learned
        except ImportError:
            pass
        else:
            raise SystemExit("teselado.learned imported without torch")
        print("ok")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.stdout, r.stderr)


def _free_cuda_gb():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip().splitlines()[0]
    used, total = (float(v) for v in out.split(","))
    return (total - used) / 1024.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_memory_budget_on_cuda(capsys):
    free = _free_cuda_gb()
    if free < 3.0:
        pytest.skip(f"under 3 GB of GPU memory free ({free:.2f} GB)")
    from learned_cases import measure_peak_cuda

    peak = measure_peak_cuda("tessellation")
    print(f"peak CUDA memory tessellation: {peak / 2**30:.3f} GiB ({peak} bytes), {free:.2f} GB free before")
    assert peak <= 2.5e9, peak
