"""``offset-grid``: the base with offsets chosen for rate alone, the reference for the price of conservation."""
from __future__ import annotations

import numpy as np
import pytest
from field_helpers import smooth_field

from teselado.certify import recovery_inputs, regions_for
from teselado.codecs import get
from teselado.description import Description, DescriptionError
from teselado.domain import Domain
from teselado.offsets import offsets_stream, region_errors


def _setup():
    x = smooth_field((48, 40), np.random.default_rng(3), noise=0.01)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    return x, dom, eps, 0.01 * eps * 64


def test_it_holds_the_pointwise_bound_and_no_conservation_record():
    x, dom, eps, tau = _setup()
    codec = get("offset-grid", block=8)
    assert codec.supports_conservation is False
    assert codec.params["base"] == "lorenzo"
    desc = Description.from_bytes(codec.encode(x, dom, eps, tau=tau).to_bytes())
    assert desc.header["conservation"] is None
    assert [n for n, _ in desc.streams] == ["base.residual", "base.escapes", "offsets"]
    y = codec.decode(desc, dom)
    assert y.dtype == x.dtype and np.abs(y - x).max() <= eps
    held = get("certified", block=8).encode(x, dom, eps, tau=tau)
    assert desc.header["codec"]["params"]["offset_count"] == held.header["codec"]["params"]["offset_count"]
    assert desc.payload_bits <= held.payload_bits


def _peaks():
    """A 3-D field that is zero but for three small blobs, with a bound of 1e-2 of its range."""
    x = np.zeros((24, 24, 24), dtype="float32")
    rng = np.random.default_rng(1)
    for _ in range(3):
        c = [rng.integers(2, 21) for _ in range(3)]
        x[tuple(slice(a, a + 2) for a in c)] += 1.0
    return x, Domain.grid(x.shape), 1e-2


def _base_and_constant_offsets(desc, x, dom, eps_q, n_regions):
    """Payload bytes of Lorenzo at ``eps_q`` plus those of every region on the centre of the grid."""
    k = desc.header["codec"]["params"]["offset_count"]
    base = get("lorenzo").encode(x, dom, eps_q).payload_bits // 8
    return base + len(offsets_stream(np.full(n_regions, k // 2), k).data)


def test_it_never_writes_more_than_the_base_and_constant_offsets():
    x, dom, eps = _peaks()
    codec = get("offset-grid", block=8)
    desc = codec.encode(x, dom, eps, tau=0.01 * eps * 512)
    params = desc.header["codec"]["params"]
    eps_q = codec._eps_q(params, x.dtype, float(x.min()), float(x.max()), eps)
    assert desc.payload_bits // 8 <= _base_and_constant_offsets(desc, x, dom, eps_q, 27)


def test_the_certified_recovery_never_writes_more_where_the_centre_conserves():
    x, dom, eps = _peaks()
    tau = eps * 512
    desc = get("certified", block=8, offset_count=101).encode(x, dom, eps, tau=tau)
    state = recovery_inputs(desc, dom)
    labels, n_regions = regions_for(dom, "blocks", 8)
    k = state["offset_count"]
    r = x.reshape(-1).astype(np.float64) - state["prediction"]
    centre = region_errors(r, dom.weights(), labels, n_regions, state["step"], k)[:, k // 2]
    assert (np.abs(centre) <= 0.99 * tau).all()  # every region conserves on the centre of the grid
    assert desc.payload_bits // 8 <= _base_and_constant_offsets(desc, x, dom, state["eps_q"], n_regions)


def test_the_count_can_be_given_and_then_tau_is_not_needed():
    x, dom, eps, _ = _setup()
    codec = get("offset-grid", block=8, offset_count=7)
    desc = codec.encode(x, dom, eps)
    assert desc.header["codec"]["params"]["offset_count"] == 7
    assert np.abs(codec.decode(desc, dom) - x).max() <= eps


def test_it_refuses_what_it_cannot_do():
    x, dom, eps, _ = _setup()
    with pytest.raises(ValueError, match="tau"):
        get("offset-grid").encode(x, dom, eps)
    with pytest.raises(ValueError, match="residual grid"):
        get("offset-grid", base="zstd")
    with pytest.raises(ValueError, match="offset_count"):
        get("offset-grid", offset_count=0)
    with pytest.raises(ValueError, match="unknown"):
        get("offset-grid", beta=0.1)
    desc = get("offset-grid", block=8).encode(x, dom, eps, tau=1.0)
    with pytest.raises(DescriptionError, match="domain"):
        get("offset-grid").decode(desc, Domain.grid((40, 48)))
