"""The ``rate`` choice of the offsets is measured with the coder the base writes with, and never costs more than its
own starting points."""
from __future__ import annotations

import numpy as np
import pytest

from teselado import offsets as O
from teselado.codecs.base import get
from teselado.description import Description
from teselado.domain import Domain


def _field(seed: int):
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(16, 49)), int(rng.integers(16, 49)))
    g = np.indices(shape) / np.array(shape)[:, None, None]
    u = np.sin(rng.uniform(2, 8) * g[0]) * np.cos(rng.uniform(0, 6) * g[1])
    u = u + np.where(g[1] > rng.uniform(0.2, 0.8), rng.uniform(0.01, 0.5) * rng.standard_normal(shape), 0)
    return u, Domain.grid(shape), float(10 ** rng.uniform(-3, -1)) * float(u.max() - u.min()), int(rng.choice([4, 8]))


def _regions(dom, block):
    from teselado.certify import regions_for

    return regions_for(dom, "blocks", block)


def _centre_limit(codec_id, mode, x, dom, desc, block):
    """The base at the bound of the offsets plus a constant offsets stream."""
    from teselado.conserve_baselines import OffsetGridCodec

    p = desc.header["codec"]["params"]
    eps_q = OffsetGridCodec._eps_q(p, x.dtype, float(x.min()), float(x.max()), desc.header["bound"]["eps"])
    base = get(codec_id, residual_coding=mode).encode(x, dom, eps_q)
    k = p["offset_count"]
    _, n = _regions(dom, block)
    constant = len(O.offsets_stream(np.full(n, k // 2), k).data) if k > 1 else 0
    return base.payload_bits + 8 * constant


@pytest.mark.parametrize("mode", ["plain", "adaptive"])
@pytest.mark.parametrize("base", ["lorenzo", "legendre"])
def test_the_offsets_cost_at_most_the_base_and_a_constant_stream(base, mode):
    over = []
    for seed in range(40):
        x, dom, eps, block = _field(seed)
        codec = get("offset-grid", base=base, base_params={"residual_coding": mode}, block=block,
                    offset_count=int(np.random.default_rng(seed).integers(2, 200)))
        desc = codec.encode(x, dom, eps)
        if desc.payload_bits > _centre_limit(base, mode, x, dom, desc, block):
            over.append(seed)
    assert not over


@pytest.mark.parametrize("mode", ["plain", "adaptive"])
@pytest.mark.parametrize("base", ["lorenzo", "legendre"])
def test_rate_never_writes_more_payload_than_smallest_error(base, mode):
    over = []
    for seed in range(40):
        x, dom, eps, block = _field(seed)
        tau = 0.02 * eps * block * block
        kw = dict(base=base, base_params={"residual_coding": mode}, block=block, mechanism="offset")
        rate = get("certified", **kw).encode(x, dom, eps, tau=tau)
        least = get("certified", offset_choice="smallest-error", **kw).encode(x, dom, eps, tau=tau)
        if rate.payload_bits > least.payload_bits:
            over.append((seed, rate.payload_bits, least.payload_bits))
    assert not over


def _review_field(n: int):
    g = np.indices((n, n)) / float(n)
    rng = np.random.default_rng(0)
    return np.sin(6 * g[0]) + np.where(g[1] > 0.5, 0.3 * rng.standard_normal((n, n)), 0), Domain.grid((n, n))


def test_the_input_of_the_review_over_adaptive_lorenzo_stays_under_the_limit():
    x, dom = _review_field(256)
    eps = 1e-2 * float(x.max() - x.min())
    codec = get("offset-grid", base="lorenzo", base_params={"residual_coding": "adaptive"}, block=16, offset_count=102)
    desc = codec.encode(x, dom, eps)
    assert desc.payload_bits <= _centre_limit("lorenzo", "adaptive", x, dom, desc, 16)


def test_the_input_of_the_review_over_the_default_tessellation_stays_under_the_limit():
    pytest.importorskip("vector_quantize_pytorch")
    import teselado.learned  # noqa: F401  (registers the learned codecs)
    from teselado.conserve_baselines import OffsetGridCodec

    x, dom = _review_field(64)
    eps = 1e-1 * float(x.max() - x.min())
    base = get("tessellation").init_untrained(seed=0)
    codec = OffsetGridCodec.with_base(base, block=8, offset_count=32)
    desc = codec.encode(x, dom, eps)
    eps_q = OffsetGridCodec._eps_q(desc.header["codec"]["params"], x.dtype, float(x.min()), float(x.max()), eps)
    own = base.encode(x, dom, eps_q)
    constant = len(O.offsets_stream(np.full(64, 16), 32).data)
    assert desc.payload_bits <= own.payload_bits + 8 * constant
    assert np.abs(codec.decode(Description.from_bytes(desc.to_bytes()), dom) - x).max() <= eps


@pytest.mark.parametrize("base", ["lorenzo", "legendre"])
def test_the_static_size_of_a_plain_base_is_the_size_it_writes(base):
    """So a plain base needs no measure of its own: ``choose`` compares with the size of one static table."""
    codec = get(base)
    for seed in range(12):
        x, dom, eps, _ = _field(seed)
        desc = codec.encode(x, dom, eps)
        _, q = codec.residual_parts(desc, dom)
        q = q + np.random.default_rng(seed).integers(-2, 3, q.size)
        layout = codec.residual_layout(dom)
        sym = q if layout is None else O._symbols(q if layout[1] is None else q[layout[1]], layout[0])
        assert len(O.encode_ints(sym)) == len(codec.residual_stream(q, dom).data)


def test_choose_measures_the_candidates_with_the_coder_it_is_given():
    """The candidates kept for the end are the centre, the smallest error and the best pass."""
    x, dom, eps, block = _field(3)
    lab, n = _regions(dom, block)
    w, r, step = dom.weights(), x.reshape(-1), 2 * eps
    tau_p = 0.5 * eps * float(np.bincount(lab, weights=w).max())
    errors = np.abs(O.region_errors(r, w, lab, n, step, 16))
    ok = errors <= tau_p
    centre = np.where(ok, np.abs(np.arange(16) - 8), 16).argmin(axis=1)
    least = np.where(ok, errors, np.inf).argmin(axis=1)
    for sizes, want in (([0, 10**6, 10**6], centre), ([10**6, 0, 10**6], least)):
        calls = iter(sizes)
        got = O.choose(r, w, lab, n, step, 16, tau_p, coded=lambda q: next(calls))
        assert np.array_equal(got, want)
    calls = []
    O.choose(r, w, lab, n, step, 16, None, coded=lambda q: calls.append(q) or len(calls))
    assert len(calls) == 2  # without tau there is no smallest-error candidate
