"""The residual grid: a codec that ends in a uniform quantizer of a residual exposes its prediction and its codes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pinned_cases as P
import pytest

from teselado.codecs import NotApplicableError, available, get
from teselado.codecs.base import EscapeCoder
from teselado.description import Description

GRID_CODECS = {"lorenzo", "legendre", "patch-pca", "shape-gain-vq", "vqvae", "fsq", "rfsq", "set-field", "tessellation"}


def _registry():
    try:
        import teselado.learned  # noqa: F401
    except ImportError:
        pass
    return [c for c in available() if not c.startswith("test-")]


def _build(cid, domain):
    params = {"residual_coding": "plain"} if cid == "tessellation" else {}  # its default is adaptive
    codec = get(cid, **P.TINY.get(cid, {}), **params)
    if hasattr(codec, "init_untrained"):
        codec.init_untrained(-2.0, 2.0, seed=5)
    elif getattr(codec, "trainable", False):
        codec.fit([P.field_of(domain) for _ in range(4)], domain, seed=0)
    return codec


def test_the_codecs_with_a_residual_grid():
    torch_free = {"lorenzo", "legendre", "patch-pca", "shape-gain-vq"}
    have = {c for c in _registry() if type(get(c)).residual_grid}
    assert have == (GRID_CODECS if "set-field" in _registry() else torch_free)


@pytest.mark.parametrize("kind", ["grid", "mesh"])
@pytest.mark.parametrize("cid", _registry())
def test_prediction_and_codes_rebuild_the_decode_and_pack_into_the_residual_stream(cid, kind):
    domain = P.domain_of(kind)
    if not type(get(cid)).residual_grid:
        for call in (lambda: get(cid).residual_parts(None, domain), lambda: get(cid).residual_stream([0], domain),
                     lambda: get(cid).residual_layout(domain)):
            with pytest.raises(ValueError, match="residual grid"):
                call()
        return
    try:
        codec = _build(cid, domain)
        x = P.field_of(domain)
        eps = P.bound(x)
        desc = codec.encode(x, domain, eps)
    except NotApplicableError:
        pytest.skip(f"{cid} does not apply to a {domain.kind}")
    p, q = codec.residual_parts(desc, domain)
    assert p.dtype == np.float64 and p.shape == (domain.n_values,)
    assert q.dtype == np.int64 and q.shape == (domain.n_values,)
    esc, _ = EscapeCoder.decode(desc.stream("escapes"), x.dtype)
    keep = np.setdiff1d(np.arange(domain.n_values), esc)
    y = codec.decode(desc, domain).reshape(-1)
    built = (p + q.astype(np.float64) * (2.0 * eps)).astype(x.dtype)
    assert np.array_equal(built[keep], y[keep])
    spec = codec.residual_stream(q, domain)
    entry = next(e for e in desc.header["streams"] if e["name"] == "residual")
    assert (spec.name, spec.role, spec.coder, spec.count) == ("residual", entry["role"], entry["coder"], entry["count"])
    assert spec.data == desc.stream("residual")
    layout = codec.residual_layout(domain)
    assert (layout is None) == (cid != "lorenzo")


def _same(a: np.ndarray, b: np.ndarray, exact: bool, eps: float) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape
    if exact or sys.platform == "win32":  # the platform the pins were written on
        assert np.array_equal(a, b)
    else:
        assert np.abs(a.astype(np.float64) - b.astype(np.float64)).max() <= 1e-3 * eps


def _pinned(name, table):
    cid, kind, params = table[name]
    if cid in P.LEARNED:
        pytest.importorskip("vector_quantize_pytorch")
    domain = P.domain_of(kind)
    codec = P.make(cid, params, domain, P.state_name(name, cid))
    desc = Description.from_bytes((P.PINNED / f"{name}.tsd").read_bytes())
    return cid, domain, codec, desc


@pytest.mark.parametrize("name", list(P.PLAIN))
def test_descriptions_pinned_at_the_branch_base_decode_to_the_same_bytes(name):
    cid, domain, codec, desc = _pinned(name, P.PLAIN)
    want = np.load(Path(P.PINNED) / f"{name}.npy")
    _same(codec.decode(desc, domain), want, cid == "lorenzo", float(desc.header["bound"]["eps"]))


@pytest.mark.parametrize("name", list(P.CERTIFIED))
def test_projection_descriptions_pinned_at_the_branch_base_decode_to_the_same_bytes(name):
    cid, domain, codec, desc = _pinned(name, P.CERTIFIED)
    assert "mechanism" not in desc.header["codec"]["params"]
    want = np.load(Path(P.PINNED) / f"{name}.npy")
    _same(codec.decode(desc, domain), want, cid == "certified", float(desc.header["bound"]["eps"]))


@pytest.mark.parametrize("name", list(P.CERTIFIED))
def test_the_projection_writes_what_the_branch_base_wrote_plus_the_mechanism(name):
    cid, _, _ = P.CERTIFIED[name]
    if cid == "tesela":
        pytest.importorskip("vector_quantize_pytorch")
        if sys.platform != "win32":
            pytest.skip("the network encode is pinned on the platform it was written on")
    old = Description.from_bytes((P.PINNED / f"{name}.tsd").read_bytes())
    _, _, _, new = P.encode(name, P.CERTIFIED, mechanism="projection")
    head = {**new.header, "codec": {**new.header["codec"], "params": dict(new.header["codec"]["params"])}}
    assert head["codec"]["params"].pop("mechanism") == "projection"
    head["codec"]["engine_version"] = old.header["codec"]["engine_version"]
    del head["crc32"]  # the seal of the header came after the release that wrote the pinned description
    assert head == old.header
    assert new.streams == old.streams
