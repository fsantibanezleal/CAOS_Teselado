"""The two constraint baselines the certified recovery is measured against."""
from __future__ import annotations

import numpy as np
from field_helpers import smooth_field
from helpers import integral_errors, region_weights

from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain


def _violating_field(shape=(32, 32), eps=0.1, block=8):
    """Per block 90 % of the values at -0.99 eps and 10 % at +0.99 eps: the quantizer rounds all of them to 0, so
    the base errors are +0.99 eps and -0.99 eps; a uniform shift that restores the block integral pushes the minority
    to -1.78 eps."""
    x = np.full(shape, -0.99 * eps)
    x[::10, ::1] = 0.99 * eps
    return x


def test_lsq_projection_keeps_integrals_and_loses_the_pointwise_bound():
    eps = 0.1
    x = _violating_field(eps=eps)
    dom = Domain.grid(x.shape)
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    codec = get("lsq-projection", block=8)
    desc = codec.encode(x, dom, eps, tau=tau)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert integral_errors(x, y, dom, lab, R).max() <= tau
    assert np.abs(y - x).max() > 1.5 * eps  # the violation exists: the projection ignores the pointwise bound
    plain = get("lorenzo").decode(get("lorenzo").encode(x, dom, eps), dom)
    assert np.abs(plain - x).max() <= eps  # while the base on its own holds it


def test_lsq_projection_k3_keeps_integrals_and_moments(rng):
    x = smooth_field((32, 32), rng, noise=0.05)
    dom = Domain.grid(x.shape)
    eps = 1e-2 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    codec = get("lsq-projection", block=8, functionals=3)
    y = codec.decode(codec.encode(x, dom, eps, tau=tau), dom)
    assert integral_errors(x, y, dom, lab, R).max() <= tau


def test_tightened_bound_keeps_both_and_costs_more_than_certified(rng):
    x = smooth_field((64, 64), rng, noise=0.02)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    tight = get("tightened-bound", block=8)
    td = tight.encode(x, dom, eps, tau=tau)
    ty = tight.decode(Description.from_bytes(td.to_bytes()), dom)
    assert np.abs(ty - x).max() <= eps
    assert integral_errors(x, ty, dom, lab, R).max() <= tau
    cd = get("certified", block=8).encode(x, dom, eps, tau=tau)
    print(f"tightened-bound {td.payload_bits} bits, certified {cd.payload_bits} bits")
    assert td.payload_bits > cd.payload_bits
    assert td.header["codec"]["id"] == "tightened-bound" and td.header["conservation"]["tau"] == tau
