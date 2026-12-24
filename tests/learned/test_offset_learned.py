"""The offset mechanism over the learned bases: the tree guard, the prefixes, the torch backend."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

from learned_cases import eps_of, field_on, make_domain  # noqa: E402

import teselado.learned  # noqa: E402,F401
from teselado.certify import recovery_inputs, regions_for  # noqa: E402
from teselado.codecs import get  # noqa: E402
from teselado.description import Description  # noqa: E402
from teselado.learned.tessellation import TeselaCodec, TessellationCodec  # noqa: E402

TINY = {"width": 16, "siren_width": 8, "p_max": 16, "p_min": 8, "l_max": 128, "l_min": 64}


def _base(**kw):
    return TessellationCodec(**{**TINY, **kw}).init_untrained(-3.0, 3.0, seed=2)


def _setup(kind):
    dom = make_domain(kind)
    x = field_on(dom, seed=4, stress=True)
    eps = eps_of(x, 0.02)
    lab, R = regions_for(dom, "blocks", 8)
    w = dom.weights()
    tau = 0.01 * eps * float(np.bincount(lab, weights=w).max())
    return dom, x, eps, tau, lab, R, w


def _check(x, y, eps, tau, lab, R, w):
    d = (y.astype(np.float64) - x.astype(np.float64)).reshape(-1)
    assert np.abs(d).max() <= eps
    assert np.abs(np.bincount(lab, weights=w * d, minlength=R)).max() <= tau


@pytest.mark.parametrize("kind", ["grid", "mesh2d"])
def test_tesela_takes_the_offsets_and_keeps_the_base_prefixes(kind):
    dom, x, eps, tau, lab, R, w = _setup(kind)
    base = _base()
    codec = TeselaCodec.with_base(base, block=8)
    desc = Description.from_bytes(codec.encode(x, dom, eps, tau=tau).to_bytes())
    p = desc.header["codec"]["params"]
    assert p["mechanism"] == "offset" and desc.streams[-1][0] == "offsets"
    _check(x, codec.decode(desc, dom), eps, tau, lab, R, w)

    eps_q = recovery_inputs(desc, dom, codec=codec)["eps_q"]
    own = TessellationCodec(**{k: v for k, v in p["base_params"].items() if k != "state_sha256"})
    own._module, own._lo, own._hi = base._module, base._lo, base._hi
    own._set_state(base._meta, base._state)
    alone = own.encode(x, dom, eps_q)
    for name, data in alone.streams:
        if name not in ("residual", "escapes"):
            assert desc.stream("base." + name) == data
    assert desc.header["prefixes"] == alone.header["prefixes"]
    for pre in desc.header["prefixes"]:
        y = codec.decode_prefix(desc, dom, pre["level"])
        assert np.array_equal(y, base.decode_prefix(alone, dom, pre["level"]))
        bounds = codec.prefix_bounds(desc, dom, pre["level"])
        assert np.array_equal(bounds, base.prefix_bounds(alone, dom, pre["level"]))
        assert (np.abs(y - x) <= bounds).all()
        short = Description.from_bytes(desc.truncate(pre["streams"]).to_bytes())
        assert np.array_equal(codec.decode_prefix(short, dom, pre["level"]), y)
    info = codec.inspect(desc, dom)
    assert info["value_leaf"].size == dom.n_values and "base.offsets" not in list(info["stream_names"])


def test_the_tree_guard_records_its_choice_under_the_offsets():
    dom = make_domain("grid")
    y, z = np.mgrid[0 : dom.shape[0], 0 : dom.shape[1]]
    x = np.exp(-((y - 8.0) ** 2 + (z - 8.0) ** 2) / 8.0).astype("float32")  # a localized bump
    eps = 1e-2 * float(x.max() - x.min())
    base = _base()
    codec = TeselaCodec.with_base(base, block=8)
    desc = codec.encode(x, dom, eps, tau=0.01 * eps * 64)
    _, record = base.encode_with_record(x, dom, recovery_inputs(desc, dom, codec=codec)["eps_q"])
    bp = desc.header["codec"]["params"]["base_params"]
    assert bp.get("fixed_patch") == record["guard"]["patch"]
    assert bp["adapt_tree"] == (record["guard"]["kept"] == "pruned")
    assert np.abs(codec.decode(desc, dom) - x).max() <= eps


def test_offset_grid_over_the_tessellation():
    dom, x, eps, tau, *_ = _setup("grid")
    base = _base()
    codec = get("offset-grid").with_base(base, block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    assert np.abs(codec.decode(Description.from_bytes(desc.to_bytes()), dom) - x).max() <= eps


@pytest.mark.parametrize("name", ["lorenzo", "tesela"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_torch_backend_gives_the_same_bits(name, dtype):
    dom, x, eps, tau, *_ = _setup("grid")
    x = x.astype(dtype)
    codec = get("certified", block=8) if name == "lorenzo" else TeselaCodec.with_base(_base(), block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    assert desc.header["codec"]["params"]["mechanism"] == "offset"
    a = codec.decode(desc, dom)
    b = codec.decode(desc, dom, backend="torch", device="cpu")
    assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
