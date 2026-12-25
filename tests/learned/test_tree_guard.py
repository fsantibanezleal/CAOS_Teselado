"""The tree guard of the tessellation codec: the encoder also codes the field with every fixed tree of its patch range
and keeps the description with the fewest payload bits (a tie keeps the pruned tree, then the smaller patch)."""
from __future__ import annotations

import hashlib
import os
import platform
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from teselado import tessellate as T  # noqa: E402
from teselado.certify import CertifiedCodec  # noqa: E402
from teselado.conserve_baselines import OffsetGridCodec, RestoreCodec, TightenedBoundCodec  # noqa: E402
from teselado.description import Description  # noqa: E402
from teselado.domain import Domain  # noqa: E402
from teselado.learned.tessellation import TeselaCodec, TessellationCodec  # noqa: E402

N = 64
PATCHES = (8, 16, 32, 64)
EPS = (1e-2, 1e-3)


def _codec(**params) -> TessellationCodec:
    """The untrained fixture codec of the product's gate."""
    # plain residual: these tests are about the guard over one pricing (test_tessellation_residual.py has both)
    return TessellationCodec(n_quantizers=3, residual_coding="plain", **params).init_untrained(-1.0, 1.0, seed=3)


def _grid() -> tuple[np.ndarray, np.ndarray]:
    g = np.linspace(0.0, 1.0, N)
    return np.meshgrid(g, g, indexing="ij")


def bump_field() -> np.ndarray:
    """Zero but one narrow Gaussian: exp(-((i - 20)^2 + (j - 41)^2) / (2 * 3^2)) at the grid indices i, j."""
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.exp(-((i - 20.0) ** 2 + (j - 41.0) ** 2) / (2.0 * 3.0**2))


def smooth_field() -> np.ndarray:
    x, y = _grid()
    return np.sin(6.0 * x) * np.cos(5.0 * y)


def two_scale_field() -> np.ndarray:
    x, y = _grid()
    return 0.2 * np.sin(3.0 * x) + np.where(x > 0.5, 0.5 * np.sin(40.0 * y), 0.0)


FIELDS = {"bump": bump_field, "smooth": smooth_field, "two-scale": two_scale_field}


@pytest.fixture(scope="module")
def guarded() -> TessellationCodec:
    return _codec()


@pytest.fixture(scope="module")
def runs(guarded):
    """(field, eps) -> (description, record) of the guarded codec and the fixed codecs' descriptions."""
    domain = Domain.grid((N, N))
    out = {}
    for name, make in FIELDS.items():
        x = make()
        for eps in EPS:
            desc, rec = guarded.encode_with_record(x, domain, eps)
            fixed = {p: _codec(adapt_tree=False, fixed_patch=p).encode(x, domain, eps) for p in PATCHES}
            off = _codec(tree_guard=False).encode(x, domain, eps)
            out[name, eps] = (desc, rec, fixed, off)
    return out


@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("name", list(FIELDS))
def test_guarded_bits_are_at_most_every_fixed_tree_and_the_unguarded(runs, name, eps):
    desc, rec, fixed, off = runs[name, eps]
    best = min(d.payload_bits for d in fixed.values())
    fixed_bits = [d.payload_bits for d in fixed.values()]
    assert desc.payload_bits <= best, f"{name}: guarded {desc.payload_bits}, fixed {fixed_bits}"
    assert desc.payload_bits <= off.payload_bits
    if name == "bump":
        assert desc.payload_bits < off.payload_bits, "the localized bump is the case the pruning estimate misses"


@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("name", list(FIELDS))
def test_a_kept_fixed_tree_is_byte_identical_to_the_fixed_codec(runs, name, eps):
    desc, rec, fixed, off = runs[name, eps]
    g = rec["guard"]
    if g["kept"] == "fixed":
        assert desc.to_bytes() == fixed[g["patch"]].to_bytes()
        assert desc.header["codec"]["params"]["adapt_tree"] is False
        assert desc.header["codec"]["params"]["fixed_patch"] == g["patch"]
    else:
        assert g["patch"] is None and desc.payload_bits == off.payload_bits
    assert any(c["tree"] == g["kept"] and c["patch"] == g["patch"] for c in g["candidates"])


def test_the_bump_keeps_a_fixed_tree(runs):
    assert runs["bump", 1e-2][1]["guard"]["kept"] == "fixed"


@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("name", list(FIELDS))
def test_the_record_lists_the_candidates_and_the_kept_one_has_the_fewest_bits(runs, name, eps):
    desc, rec, fixed, off = runs[name, eps]
    cands = rec["guard"]["candidates"]
    assert cands[0] == {"tree": "pruned", "patch": None, "payload_bits": off.payload_bits}
    assert [(c["tree"], c["patch"]) for c in cands[1:]] == [("fixed", p) for p in PATCHES]
    assert [c["payload_bits"] for c in cands[1:]] == [fixed[p].payload_bits for p in PATCHES]
    assert desc.payload_bits == min(c["payload_bits"] for c in cands)
    first = min(cands, key=lambda c: c["payload_bits"])  # candidates are in tie order: pruned, then smaller patches
    assert (rec["guard"]["kept"], rec["guard"]["patch"]) == (first["tree"], first["patch"])
    assert rec["actual_bits"] == int(8 * sum(len(d) for n, d in desc.streams if n != "escapes"))
    assert sum(rec["actual_by_stream"].values()) >= rec["actual_bits"]


@pytest.mark.parametrize("eps", EPS)
@pytest.mark.parametrize("name", list(FIELDS))
def test_the_kept_description_decodes_within_eps_and_every_prefix_bound_holds(guarded, runs, name, eps):
    desc = runs[name, eps][0]
    domain, x = Domain.grid((N, N)), FIELDS[name]()
    assert np.abs(guarded.decode(desc, domain) - x).max() <= eps * (1.0 + 1e-9)
    for p in desc.header["prefixes"]:
        got = guarded.decode_prefix(desc, domain, p["level"])
        bound = guarded.prefix_bounds(desc, domain, p["level"])
        assert (np.abs(got - x) <= bound + 1e-12).all(), f"prefix level {p['level']}"


def test_tree_guard_false_is_the_pruned_candidate_of_the_guarded_run(runs):
    for (name, eps), (desc, rec, fixed, off) in runs.items():
        assert off.header["codec"]["params"].get("tree_guard") is None
        assert off.payload_bits == rec["guard"]["candidates"][0]["payload_bits"]
        if rec["guard"]["kept"] == "pruned":
            assert dict(desc.streams) == dict(off.streams)


def test_adapt_tree_false_never_guards():
    domain, x = Domain.grid((N, N)), bump_field()
    plain = _codec(adapt_tree=False, fixed_patch=16)
    desc, rec = plain.encode_with_record(x, domain, 1e-2)
    assert "guard" not in rec
    assert "tree_guard" in desc.header["codec"]["params"], "the header records the parameter the codec was built with"


# the platform the byte pin below was recorded on (the learned codecs are not bit exact across platforms)
PIN_PLATFORM = ("win32", "AMD64", "2.16.0+cpu")
PIN_ENGINE_VERSION = "0.1.0"


def test_tree_guard_false_keeps_the_bytes_of_the_release_before_the_guard():
    """sha256 of the description of the bump at eps 1e-2 on the untrained fixture codec, recorded on the engine at the
    merge of the grid-offsets unit (c31ee0d), before the guard; the engine version is the one the pin was recorded
    under."""
    forced = os.environ.get("TESELADO_TEST_PLATFORM_KEY")
    key = tuple(forced.split("|")) if forced else (sys.platform, platform.machine(), torch.__version__)
    if key != PIN_PLATFORM:
        pytest.skip(f"the byte pin was recorded on {PIN_PLATFORM}: it is platform-specific (rounding of torch)")
    desc = _codec(tree_guard=False, decoder_precision="single").encode(bump_field(), Domain.grid((N, N)), 1e-2)
    desc.header["codec"]["engine_version"] = PIN_ENGINE_VERSION
    del desc.header["crc32"]  # the pinned bytes predate the seal of the header
    assert desc.payload_bits == 5288
    want = "daeb4c1b26b568f1c14dd148286bbc9012b96b46468ccf00d50f54adfcf6ab32"
    assert hashlib.sha256(desc.to_bytes()).hexdigest() == want


def test_a_field_no_larger_than_p_max_decodes_within_eps():
    domain = Domain.grid((32, 32))
    g = np.linspace(0.0, 1.0, 32)
    x = np.exp(-((g[:, None] - 0.3) ** 2 + (g[None, :] - 0.6) ** 2) / 0.003)
    codec = _codec()
    desc, rec = codec.encode_with_record(x, domain, 1e-3)
    assert [c["patch"] for c in rec["guard"]["candidates"][1:]] == [8, 16, 32, 64]  # the codec's range, not the field's
    assert np.abs(codec.decode(desc, domain) - x).max() <= 1e-3 * (1.0 + 1e-9)


def _cloud(n: int = 3000):
    rng = np.random.default_rng(5)
    pts = rng.random((n, 2))
    x = 0.4 * np.sin(5.0 * pts[:, 0]) + np.exp(-(((pts - [0.7, 0.3]) ** 2).sum(1)) / 0.002)
    return Domain.pointcloud(pts), x


def test_a_point_cloud_runs_the_guard_over_the_point_count_sizes_and_decodes():
    domain, x = _cloud()
    codec = _codec(l_min=64, l_max=1024)
    for eps in (1e-2, 1e-3):
        desc, rec = codec.encode_with_record(x, domain, eps)
        assert [c["patch"] for c in rec["guard"]["candidates"][1:]] == [64, 128, 256, 512, 1024]
        assert np.abs(codec.decode(desc, domain) - x).max() <= eps * (1.0 + 1e-9)
        for p in desc.header["prefixes"]:
            got = codec.decode_prefix(desc, domain, p["level"])
            assert (np.abs(got - x) <= codec.prefix_bounds(desc, domain, p["level"]) + 1e-12).all()
        fixed = {p: _codec(l_min=64, l_max=1024, adapt_tree=False, fixed_patch=p).encode(x, domain, eps)
                 for p in (64, 128, 256, 512, 1024)}
        assert desc.payload_bits <= min(d.payload_bits for d in fixed.values())
        g = rec["guard"]
        if g["kept"] == "fixed":
            assert desc.to_bytes() == fixed[g["patch"]].to_bytes()


def test_fixed_patch_sizes_double_from_the_minimum_and_include_the_maximum():
    assert T.fixed_patch_sizes(8, 64) == [8, 16, 32, 64]
    assert T.fixed_patch_sizes(64, 1024) == [64, 128, 256, 512, 1024]
    assert T.fixed_patch_sizes(100, 1000) == [100, 200, 400, 800, 1000]
    assert T.fixed_patch_sizes(64, 64) == [64]


def test_the_parameter_is_validated_and_a_header_without_it_decodes():
    for bad in (1, 0, "yes", None, 1.0):
        with pytest.raises(ValueError, match="tree_guard"):
            TessellationCodec(tree_guard=bad)
    assert TessellationCodec().params["tree_guard"] is True
    assert TessellationCodec(tree_guard=False).params["tree_guard"] is False
    domain, x = Domain.grid((N, N)), two_scale_field()
    codec = _codec(tree_guard=False)
    desc = codec.encode(x, domain, 1e-2)
    assert "tree_guard" not in desc.header["codec"]["params"]
    assert np.abs(_codec().decode(Description.from_bytes(desc.to_bytes()), domain) - x).max() <= 1e-2 * (1.0 + 1e-9)


def test_two_runs_give_the_same_bytes():
    domain, x = Domain.grid((N, N)), bump_field()
    a = _codec().encode(x, domain, 1e-2).to_bytes()
    b = _codec().encode(x, domain, 1e-2).to_bytes()
    assert a == b


def test_the_certified_recovery_over_the_guarded_base_records_the_kept_tree_and_decodes():
    from teselado.learned.tessellation import TeselaCodec

    domain, x = Domain.grid((N, N)), bump_field()
    eps = 1e-2
    codec = TeselaCodec.with_base(_codec(), regions="blocks", block=16)
    desc = codec.encode(x, domain, eps, tau=0.5 * eps)
    bp = desc.header["codec"]["params"]["base_params"]
    assert bp["adapt_tree"] is False and bp["fixed_patch"] in PATCHES, "the bump keeps a fixed tree here too"
    y = codec.decode(Description.from_bytes(desc.to_bytes()), domain)
    assert np.abs(y - x).max() <= eps * (1.0 + 1e-9)
    for p in desc.header["prefixes"]:
        got = codec.decode_prefix(desc, domain, p["level"])
        assert (np.abs(got - x) <= codec.prefix_bounds(desc, domain, p["level"]) + 1e-12).all()
    plain = TeselaCodec.with_base(_codec(tree_guard=False), regions="blocks", block=16)
    off = plain.encode(x, domain, eps, tau=0.5 * eps)
    assert off.header["codec"]["params"]["base_params"].get("adapt_tree", True) is True
    assert desc.payload_bits < off.payload_bits


def test_the_certified_recovery_keeps_the_pruned_base_when_it_is_smallest():
    from teselado.learned.tessellation import TeselaCodec

    domain, x = Domain.grid((N, N)), two_scale_field()
    codec = TeselaCodec.with_base(_codec(), regions="blocks", block=16)
    desc = codec.encode(x, domain, 1e-2, tau=0.5e-2)
    assert desc.header["codec"]["params"]["base_params"]["adapt_tree"] is True
    assert np.abs(codec.decode(desc, domain) - x).max() <= 1e-2 * (1.0 + 1e-9)


WRAPPERS = {
    "certified-offset": (CertifiedCodec, {"mechanism": "offset"}),
    "certified-projection": (CertifiedCodec, {"mechanism": "projection", "beta": 0.05, "anchor": "none"}),
    "tesela": (TeselaCodec, {}),
    "offset-grid": (OffsetGridCodec, {}),
    "restore": (RestoreCodec, {}),
    "tightened-bound": (TightenedBoundCodec, {}),
}


@pytest.mark.parametrize("mode", ["plain", "adaptive"])
@pytest.mark.parametrize("name", list(WRAPPERS))
def test_a_wrapper_records_the_fixed_tree_its_base_kept(name, mode):
    """A wrapper's header holds the base parameters its decoder reads the base streams with, the tree included."""
    cls, params = WRAPPERS[name]
    domain, eps, tau = Domain.grid((N, N)), 1e-2, 5e-3
    base = TessellationCodec(n_quantizers=3, residual_coding=mode).init_untrained(-1.0, 1.0, seed=3)
    codec = cls.with_base(base, regions="blocks", block=16, **params)
    kept = set()
    for field in FIELDS.values():
        x = field()
        desc = codec.encode(x, domain, eps, tau=tau)
        recorded = desc.header["codec"]["params"]["base_params"]
        kept.add(recorded["adapt_tree"])
        assert recorded["adapt_tree"] or recorded["fixed_patch"] in PATCHES
        assert base._wrapper_params is None and codec.params["base_params"]["adapt_tree"]  # nothing leaks to the next
        y = codec.decode(Description.from_bytes(desc.to_bytes()), domain)
        assert np.abs(y - x).max() <= eps * (1 + 1e-9)
    assert False in kept  # at least one field keeps a fixed tree, or this test shows nothing
