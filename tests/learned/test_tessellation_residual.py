"""The tessellation in adaptive mode: trees priced on the codes and on their differences, and the guard over both."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from teselado import tessellate as T  # noqa: E402
from teselado.certify import CertifiedCodec, recovery_inputs  # noqa: E402
from teselado.description import Description  # noqa: E402
from teselado.domain import Domain  # noqa: E402
from teselado.learned import tessellation as M  # noqa: E402
from teselado.learned.tessellation import TeselaCodec, TessellationCodec  # noqa: E402

N = 64
PATCHES = (8, 16, 32, 64)


def _codec(**params) -> TessellationCodec:
    return TessellationCodec(n_quantizers=3, **params).init_untrained(-1.0, 1.0, seed=3)


def _grid():
    g = np.linspace(0.0, 1.0, N)
    return np.meshgrid(g, g, indexing="ij")


def bump():
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.exp(-((i - 20.0) ** 2 + (j - 41.0) ** 2) / 18.0)


def smooth():
    x, y = _grid()
    return np.sin(6.0 * x) * np.cos(5.0 * y)


def two_scale():
    x, y = _grid()
    return 0.2 * np.sin(3.0 * x) + np.where(x > 0.5, 0.5 * np.sin(40.0 * y), 0.0)


def _cloud(n: int = 900):
    rng = np.random.default_rng(5)
    pts = rng.random((n, 2))
    return Domain.pointcloud(pts), 0.4 * np.sin(5.0 * pts[:, 0]) + np.exp(-(((pts - [0.7, 0.3]) ** 2).sum(1)) / 0.002)


FIELDS = {"bump": bump, "smooth": smooth, "two-scale": two_scale}
CASES = [("bump", 1e-2), ("smooth", 1e-3), ("two-scale", 1e-2), ("cloud", 1e-3)]


def _case(name):
    if name == "cloud":
        domain, x = _cloud()
        return domain, x, {"l_min": 64, "l_max": 256}
    return Domain.grid((N, N)), FIELDS[name](), {}


@pytest.fixture(scope="module")
def runs():
    out = {}
    for name, eps in CASES:
        domain, x, kw = _case(name)
        a, rec = _codec(**kw).encode_with_record(x, domain, eps)
        p, prec = _codec(residual_coding="plain", **kw).encode_with_record(x, domain, eps)
        out[name, eps] = (domain, x, a, rec, p, prec)
    return out


@pytest.mark.parametrize("key", CASES, ids=str)
def test_adaptive_is_never_larger_than_plain_and_keeps_the_bound(runs, key):
    domain, x, a, rec, p, prec = runs[key]
    eps = key[1]
    assert a.payload_bits <= p.payload_bits
    codec = _codec(residual_coding="plain")
    for desc in (a, p):
        back = Description.from_bytes(desc.to_bytes())
        assert np.abs(codec.decode(back, domain) - x).max() <= eps * (1 + 1e-9)
        for level in desc.header["prefixes"]:
            got = codec.decode_prefix(back, domain, level["level"])
            assert (np.abs(got - x) <= codec.prefix_bounds(back, domain, level["level"]) + 1e-12).all()
    assert a.header["codec"]["params"]["residual_coding"] == "adaptive"
    assert "residual_coding" not in p.header["codec"]["params"]


@pytest.mark.parametrize("key", CASES, ids=str)
def test_the_guard_lists_both_pricings_and_keeps_the_first_of_the_fewest_bits(runs, key):
    domain, x, a, rec, p, prec = runs[key]
    cands = rec["guard"]["candidates"]
    sizes = [64, 128, 256] if key[0] == "cloud" else list(PATCHES)
    trees = [("pruned", None)] + [("fixed", s) for s in sizes]
    assert [(c["tree"], c["patch"], c["priced_on"]) for c in cands] == [
        (t, s, by) for t, s in trees for by in ("codes", "differences")
    ]
    assert a.payload_bits == min(c["payload_bits"] for c in cands)
    first = min(cands, key=lambda c: c["payload_bits"])
    assert (rec["guard"]["kept"], rec["guard"]["patch"], rec["priced_on"]) == (
        first["tree"], first["patch"], first["priced_on"])
    assert rec["actual_bits"] == 8 * sum(len(d) for n, d in a.streams if n != "escapes")


@pytest.mark.parametrize("key", CASES, ids=str)
def test_plain_records_what_it_did(runs, key):
    rec = runs[key][5]
    assert "priced_on" not in rec and all("priced_on" not in c for c in rec["guard"]["candidates"])


def test_without_the_guard_both_pricings_are_still_compared():
    domain, x = Domain.grid((N, N)), two_scale()
    for params in ({"tree_guard": False}, {"adapt_tree": False, "fixed_patch": 16}):
        a, rec = _codec(**params).encode_with_record(x, domain, 1e-2)
        p = _codec(residual_coding="plain", **params).encode(x, domain, 1e-2)
        assert a.payload_bits <= p.payload_bits and rec["priced_on"] in ("codes", "differences")
        assert "guard" not in rec


def test_the_node_data_is_computed_once_a_tree_and_the_bytes_are_deterministic(monkeypatch):
    domain, x = Domain.grid((N, N)), bump()
    calls = []
    real = TessellationCodec._node_data

    def counted(self, *args):
        calls.append(1)
        return real(self, *args)

    monkeypatch.setattr(TessellationCodec, "_node_data", counted)
    a = _codec().encode(x, domain, 1e-2).to_bytes()
    assert len(calls) == 1 + len(PATCHES)
    assert _codec().encode(x, domain, 1e-2).to_bytes() == a


@pytest.mark.parametrize("shape", [(5, 7), (37, 100), (64, 64)])
def test_differenced_codes_of_the_nodes_are_those_of_the_field_at_their_depth(shape):
    tree = T.CandidateTree.quad(shape, 16, 8)
    rng = np.random.default_rng(1)
    cand = tree.candidates
    sizes = np.zeros(tree.n_nodes, dtype=np.int64)
    sizes[cand] = [tree.indices(n).size for n in cand]
    ptr = np.concatenate([[0], np.cumsum(sizes)])
    codes = rng.integers(-5, 6, (2, ptr[-1]))
    data = T.NodeData(tree, None, None, None, None, ptr, codes)
    got = M.differenced(data, (shape, None)).codes
    full = np.zeros((2,) + shape, dtype=np.int64)
    for depth in np.unique(tree.depth[cand]):
        nodes = cand[tree.depth[cand] == depth]
        for n in nodes:  # the codes of this depth in their places, over those of the shallower candidates
            full.reshape(2, -1)[:, tree.indices(n)] = codes[:, ptr[n] : ptr[n + 1]]
        want = np.diff(np.diff(full, axis=1, prepend=0), axis=2, prepend=0).reshape(2, -1)
        for n in nodes:
            covered = tree.indices(n)
            if depth == tree.depth[cand].min():
                continue
            assert np.array_equal(got[:, ptr[n] : ptr[n + 1]], want[:, covered])


def test_inspect_of_an_adaptive_description():
    domain, x = Domain.grid((N, N)), two_scale()
    codec = _codec()
    desc = codec.encode(x, domain, 1e-3)
    info = codec.inspect(desc, domain)
    for name in (str(n) for n in info["stream_names"]):
        ideal = info[f"ideal_bits.{name}"]
        assert (ideal >= 0).all()
        assert info["stream_bits"][list(info["stream_names"]).index(name)] >= ideal.sum() - 0.01 * ideal.sum() - 64
    assert (info["table_bits"] >= 0).all()


@pytest.mark.parametrize("kind", ["grid", "cloud"])
def test_tesela_over_an_adaptive_tessellation_holds_both_guarantees(kind):
    domain, x, kw = _case("two-scale" if kind == "grid" else "cloud")
    eps = 1e-2
    tau = 0.5 * eps
    codec = TeselaCodec.with_base(_codec(**kw), regions="blocks" if kind == "grid" else "leaves", block=16)
    desc = codec.encode(x, domain, eps, tau=tau)
    assert desc.header["codec"]["params"]["base_params"]["residual_coding"] == "adaptive"
    y = codec.decode(Description.from_bytes(desc.to_bytes()), domain)
    assert np.abs(y - x).max() <= eps * (1 + 1e-9)
    inputs = recovery_inputs(desc, domain, codec=codec)
    err = np.bincount(inputs["labels"], weights=(y - x).reshape(-1) * inputs["weights"])
    assert np.abs(err).max() <= tau * (1 + 1e-9)
    for level in desc.header["prefixes"]:
        got = codec.decode_prefix(desc, domain, level["level"])
        assert (np.abs(got - x) <= codec.prefix_bounds(desc, domain, level["level"]) + 1e-12).all()
    plain = TeselaCodec.with_base(_codec(residual_coding="plain", **kw), regions=codec.params["regions"], block=16)
    off = plain.encode(x, domain, eps, tau=tau)
    assert "residual_coding" not in off.header["codec"]["params"]["base_params"]
    assert plain.decode(off, domain).shape == y.shape


@pytest.mark.parametrize("mechanism", ["offset", "projection"])
def test_a_plain_base_leaves_no_residual_coding_in_any_wrapper_header(mechanism):
    """A header records ``residual_coding`` only when it is not plain, inside ``base_params`` as well."""
    domain, x, kw = _case("two-scale")
    eps, tau = 1e-2, 5e-3
    for cls in (CertifiedCodec, TeselaCodec):
        for mode in ("plain", "adaptive"):
            base = _codec(residual_coding=mode, **kw)
            codec = cls.with_base(base, regions="blocks", block=16, mechanism=mechanism)
            desc = codec.encode(x, domain, eps, tau=tau)
            recorded = desc.header["codec"]["params"]["base_params"]
            assert recorded.get("residual_coding") == (None if mode == "plain" else mode)
            assert base.params["residual_coding"] == mode  # the instance keeps its own parameters
            y = codec.decode(Description.from_bytes(desc.to_bytes()), domain)
            assert np.abs(y - x).max() <= eps * (1 + 1e-9)
