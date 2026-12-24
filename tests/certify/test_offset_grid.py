"""``offset-grid``: the base with offsets chosen for rate alone, the reference for the price of conservation."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import smooth_field

from teselado.codecs import get
from teselado.description import Description, DescriptionError
from teselado.domain import Domain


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
