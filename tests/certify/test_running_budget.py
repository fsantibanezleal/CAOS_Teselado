"""``running-budget``: the search of the global bound of its paper, and what happens at the arithmetic floor."""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np
import pytest
from helpers import assert_both

from teselado.certify import _default_delta, _slacks
from teselado.codecs import get
from teselado.domain import Domain
from teselado.entropy import decode_ints
from teselado.tree import point_order

# sha256 of the levels and residual streams written before the global bound became a parameter (block 8, eps 0.01,
# tau 0.0064)
BEFORE = {
    ("grid-f64", 1.0): "e8b8ac562ebb8cfa97b5494075a998a7b9ee0cb2e0e9750093b41fd12164afe7",
    ("grid-f64", 2.0): "a151c86fe624d668c7d36bdbe246f742a043ed703e46ac7fd3a65e24d0d7464e",
    ("grid-f32", 1.0): "db9ad8abaab104c933284cd2399b950ffc1afa07f280a34a2cafd8ba395ced7b",
    ("grid-f32", 2.0): "83d580a4f6b3740f8b9c7c9106cc265754c98c7dcde97fa6ab0ca25be86ce496",
    ("cloud", 1.0): "8183798b81b855130873cabafc54410864c542779f4f0145c510e811f75164e9",
    ("cloud", 2.0): "1378354d1a7b7ab4ea84ea252d9a43d6f92f48971025c0b9499620100b2454ce",
}
EPS, TAU = 0.01, 0.01 * 0.01 * 64


def _fixture(name: str):
    if name == "cloud":
        pts = np.random.default_rng(8).random((300, 2))
        dom = Domain.pointcloud(pts, np.random.default_rng(9).uniform(0.5, 2, 300))
        return np.sin(5 * pts[:, 0]) + pts[:, 1], dom
    g = np.indices((32, 32)) / 32.0
    x = np.sin(6 * g[0]) * np.cos(4 * g[1]) + 0.05 * np.random.default_rng(7).standard_normal((32, 32))
    return (x.astype("float32") if name == "grid-f32" else x), Domain.grid((32, 32))


@pytest.mark.parametrize("name, early", list(BEFORE))
def test_tighten_zero_writes_the_streams_written_before_the_search(name, early):
    x, dom = _fixture(name)
    desc = get("running-budget", block=8, early_share=early, tighten=0).encode(x, dom, EPS, tau=TAU)
    got = hashlib.sha256(desc.stream("levels") + desc.stream("residual")).hexdigest()
    assert got == BEFORE[(name, early)]
    assert desc.header["codec"]["params"]["tighten"] == 0


@pytest.mark.parametrize("codec", ["running-budget", "restore"])
def test_the_search_reaches_the_bound_at_which_the_integrals_hold_by_themselves(codec):
    """At ``eps' / 2**g <= tau_p / W_max`` no value needs a level and no region a restored value, so the search runs at
    least that far however small tau is, and never stops before g = 8."""
    x, dom = _fixture("grid-f64")
    small, seen = TAU / 40, []
    c = get(codec, block=8, delta=1e-10)
    plan, eps_q = c._prepare(x, dom, EPS, small, None, None, None)[4:]
    need = eps_q * plan.w_max / plan.tau_p
    grid = c._search(plan, eps_q)
    assert grid[-1] > 8 and 2.0 ** grid[-1] >= need > 2.0 ** grid[-2]
    assert c._search(*c._prepare(x, dom, EPS, TAU, None, None, None)[4:])[-1] == 8
    for g in grid:
        d = get(codec, block=8, delta=1e-10, tighten=g).encode(x, dom, EPS, tau=small)
        seen.append(d.payload_bits)
    auto = c.encode(x, dom, EPS, tau=small)
    assert auto.payload_bits == min(seen) and auto.header["codec"]["params"]["tighten"] == grid[seen.index(min(seen))]
    if codec == "running-budget":  # stopping at 8 would keep a larger payload here
        assert min(seen) < min(seen[: grid.index(8) + 1])
    assert_both(x, c.decode(auto, dom), dom, EPS, small, block=8)
    side = "levels" if codec == "running-budget" else "restored"
    last = get(codec, block=8, delta=1e-10, tighten=grid[-1]).encode(x, dom, EPS, tau=small)
    if codec == "restore":
        assert last.stream(side) == b""
    else:
        assert not decode_ints(last.stream(side), x.size).any()


@pytest.mark.parametrize("name", ["grid-f64", "grid-f32", "cloud"])
def test_auto_keeps_the_smallest_of_the_nine_bounds_and_the_smaller_g_on_a_tie(name):
    x, dom = _fixture(name)
    bits = [get("running-budget", block=8, tighten=g).encode(x, dom, EPS, tau=TAU).payload_bits for g in range(9)]
    auto = get("running-budget", block=8).encode(x, dom, EPS, tau=TAU)
    assert auto.payload_bits == min(bits)
    assert auto.header["codec"]["params"]["tighten"] == bits.index(min(bits))


@pytest.mark.parametrize("name", ["grid-f64", "grid-f32", "cloud"])
@pytest.mark.parametrize("tighten", [0, 3, "auto"])
def test_both_guarantees_hold_for_every_global_bound(name, tighten):
    x, dom = _fixture(name)
    codec = get("running-budget", block=8, tighten=tighten)
    y = codec.decode(codec.encode(x, dom, EPS, tau=TAU), dom)
    labels = None
    if dom.shape is None:
        from teselado.certify import regions_for

        labels = regions_for(dom, "leaves", 8)[0]
    assert_both(x, y, dom, EPS, TAU, block=8, labels=labels)


@pytest.mark.parametrize("bad", [-1, 52.5, "most", None, True])
def test_the_global_bound_parameter_is_checked(bad):
    with pytest.raises(ValueError, match="tighten"):
        get("running-budget", tighten=bad)


def test_a_bound_at_the_arithmetic_floor_is_refused_when_asked_and_skipped_by_the_search():
    x, dom = _fixture("grid-f32")
    with pytest.raises(ValueError, match="floor"):
        get("running-budget", block=8, tighten=40).encode(x, dom, EPS, tau=TAU)
    # an eps close to the float32 rounding of the values: only the coarse bounds of the search are above it
    big = (x + 100.0).astype("float32")
    desc = get("running-budget", block=8).encode(big, dom, 2e-5, tau=64 * 2e-5)
    assert desc.header["codec"]["params"]["tighten"] < 8


def _review_cloud(seed: int):
    r = np.random.default_rng(seed)
    w = 10.0 ** r.uniform(-6, 2, 16)
    dom = Domain.pointcloud(r.random((16, 2)), w)
    return (800 + r.standard_normal(16)).astype("float32"), dom


@pytest.mark.parametrize("seed, eps, tau", [(20, 0.1779266357421875, 0.004164656846298),
                                            (37, 0.01, 0.004224034038603122)])
def test_the_inputs_of_the_review_are_refused_with_the_tau_that_does(seed, eps, tau):
    x, dom = _review_cloud(seed)
    codec = get("running-budget", block=16)
    with pytest.raises(ValueError, match="too close") as info:
        codec.encode(x, dom, eps, tau=tau)
    need = float(re.search(r"at least ([0-9.e+-]+)", str(info.value)).group(1))
    y = codec.decode(codec.encode(x, dom, eps, tau=need), dom)
    lab = np.zeros(16, dtype=np.int64)
    assert np.abs(y.astype(float) - x).max() <= eps
    assert abs(float(np.bincount(lab, weights=dom.weights() * (y.astype(float) - x))[0])) <= need


def _overshooting_cloud(n: int, share: float, eps: float = 0.01):
    """A float32 cloud on which the doubled rule drives its bound under the arithmetic floor: every value sits where the
    rounding error is nearly the bound and has the same sign, so the budget runs out while half the region is left."""
    dom = Domain.pointcloud(np.stack([np.linspace(0, 1, n), np.zeros(n)], axis=1), np.ones(n))
    order = point_order(dom)
    delta = _default_delta(eps, 800.0)
    sv, si = _slacks(np.dtype("float32"), 0.0, 800.0, eps, delta, n)
    tau = float((delta + si) * n + share * sv * n)
    tau_p, eps_q = tau - (delta + si) * n, eps - delta - sv
    x = np.full(n, 800.0, dtype="float32")  # the last value sets the magnitude, and so the floor
    e, step = 0.0, math.log(1.01)
    for i in range(n - 1):
        rest = n - i
        b = (tau_p - abs(e)) / rest * (2 if rest > n / 2 else 1)
        b = min(max(b, sv), eps_q)
        m = max(math.ceil(math.log(eps_q / b) / step), 0)
        while eps_q * 1.01**-m > b:
            m += 1
        x[order[i]] = np.float32(0.99 * eps_q * 1.01**-m)
        e -= float(x[order[i]])
    return x, dom, eps, tau, tau_p


@pytest.mark.parametrize("n", [16, 40])
@pytest.mark.parametrize("share", [1.2, 1.5])
def test_a_sweep_that_ends_above_its_budget_is_run_again_with_room_for_the_floor(n, share):
    x, dom, eps, tau, tau_p = _overshooting_cloud(n, share)
    codec = get("running-budget", block=n, early_share=2.0, level_base=1.01, tighten=0)
    y = codec.decode(codec.encode(x, dom, eps, tau=tau), dom)
    assert np.abs(y.astype(float) - x).max() <= eps
    assert abs(float((y.astype(float) - x.astype(float)).sum())) <= tau_p


@pytest.mark.parametrize("seed", range(12))
def test_weights_over_nine_orders_and_tau_at_its_smallest_hold_both_guarantees(seed):
    r = np.random.default_rng(seed)
    w = 10.0 ** r.uniform(-6, 3, 64)
    dom = Domain.pointcloud(r.random((64, 2)), w)
    labels = np.arange(64) % int(r.integers(1, 65))  # down to one value a region
    x = (800 + r.standard_normal(64)).astype("float32")
    eps = 0.01
    codec = get("running-budget", regions="given")
    delta = _default_delta(eps, float(x.max() - x.min()))
    largest = np.bincount(labels).max()
    _, si = _slacks(x.dtype, float(x.min()), float(x.max()), eps, delta, int(largest))
    inside = float((delta + si) * np.bincount(labels, weights=w).max() * 1.000001)  # inside the guards of the sweep
    with pytest.raises(ValueError, match="at least") as info:
        codec.encode(x, dom, eps, tau=inside, labels=labels)
    need = float(re.search(r"at least ([0-9.e+-]+)", str(info.value)).group(1))
    y = codec.decode(codec.encode(x, dom, eps, tau=need * 1.0001, labels=labels), dom, labels=labels)
    assert np.abs(y.astype(float) - x).max() <= eps
    assert np.abs(np.bincount(labels, weights=w * (y.astype(float) - x))).max() <= need * 1.0001
