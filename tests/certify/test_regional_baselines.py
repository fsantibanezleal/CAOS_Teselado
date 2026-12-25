"""``running-budget`` and ``restore``: two published ways to hold the region integrals under a pointwise bound."""
from __future__ import annotations

import math

import numpy as np
import pytest
from helpers import assert_both, mesh_domain, power_law_field

from teselado.certify import _default_delta, _slacks, regions_for
from teselado.codecs import available, get
from teselado.codecs.base import EscapeCoder
from teselado.description import Description, DescriptionError, StreamSpec, make_description
from teselado.domain import Domain
from teselado.entropy import decode_ints

CODECS = ("running-budget", "restore")
EPS64 = np.finfo(np.float64).eps


def _roundtrip(codec, x, dom, eps, tau, labels=None):
    desc = codec.encode(x, dom, eps, tau=tau, labels=labels)
    back = Description.from_bytes(desc.to_bytes())
    return desc, codec.decode(back, dom, labels=labels)


def _tau(dom, eps, share=0.01, block=8):
    lab, n_regions = regions_for(dom, "blocks", block)
    return share * eps * float(np.bincount(lab, weights=dom.weights(), minlength=n_regions).max())


def _noise(shape, dtype="float64", seed=11, offset=0.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    for axis in range(x.ndim):
        x = np.cumsum(x, axis=axis) / 2
    return (x + offset).astype(dtype)


def test_both_are_registered_as_conserving_codecs():
    assert set(CODECS) <= set(available())
    for cid in CODECS:
        assert get(cid).supports_conservation is True


@pytest.mark.parametrize("cid", CODECS)
@pytest.mark.parametrize("shape,dtype", [((301,), "float64"), ((37, 45), "float32"), ((13, 22, 19), "float64")])
@pytest.mark.parametrize("share", [0.3, 0.01])
def test_grids_hold_both_guarantees(cid, shape, dtype, share):
    x = _noise(shape, dtype)
    dom = Domain.grid(shape)
    eps = 1e-3 * float(x.max() - x.min())
    tau = _tau(dom, eps, share)
    desc, y = _roundtrip(get(cid, block=8), x, dom, eps, tau)
    assert_both(x, y, dom, eps, tau)
    cons = desc.header["conservation"]
    assert cons["tau"] == tau and cons["regions"] == "blocks" and cons["weights"] == "cell-volume"
    assert cons["n_regions"] == regions_for(dom, "blocks", 8)[1]
    assert desc.header["codec"]["id"] == cid


def _domains():
    rng = np.random.default_rng(5)
    pts = rng.random((257, 2))
    return {
        "latlon": Domain.latlon(np.linspace(-84.0, 84.0, 19), np.linspace(0.0, 350.0, 36)),
        "mesh": mesh_domain(),
        "cloud": Domain.pointcloud(pts, weights=10.0 ** rng.uniform(-4.0, 4.0, 257)),
        "cloud3": Domain.pointcloud(rng.random((200, 3))),
    }


@pytest.mark.parametrize("cid", CODECS)
@pytest.mark.parametrize("name", ["latlon", "mesh", "cloud", "cloud3"])
def test_other_domains_hold_both_guarantees(cid, name):
    dom = _domains()[name]
    pts = dom.points()
    x = np.sin(0.05 * pts[:, 0]) + 0.3 * np.cos(pts[:, 1]) + 0.05 * np.random.default_rng(1).standard_normal(len(pts))
    x = x.reshape(dom.shape if dom.shape is not None else (dom.n_values,))
    eps = 1e-2 * float(x.max() - x.min())
    tau = _tau(dom, eps)
    _, y = _roundtrip(get(cid, block=8), x, dom, eps, tau)
    assert_both(x, y, dom, eps, tau)


@pytest.mark.parametrize("cid", CODECS)
def test_given_regions_of_uneven_size(cid):
    x = power_law_field(24, 2.0)
    dom = Domain.grid(x.shape)
    labels = np.repeat(np.arange(7), [1, 2, 3, 70, 100, 200, 200])
    eps = 1e-2
    tau = 0.01 * eps * 100
    codec = get(cid, regions="given")
    desc, y = _roundtrip(codec, x, dom, eps, tau, labels=labels)
    assert_both(x, y, dom, eps, tau, labels=labels)
    with pytest.raises(ValueError, match="labels"):
        codec.decode(desc, dom)


@pytest.mark.parametrize("cid", CODECS)
def test_float32_with_a_large_offset_and_a_tolerance_close_to_the_decoder_margins(cid):
    x = _noise((32, 40), "float32", offset=4.0e6)
    dom = Domain.grid(x.shape)
    eps = 4.0
    delta = _default_delta(eps, float(x.max() - x.min()))
    _, slack_int = _slacks(x.dtype, float(x.min()), float(x.max()), eps, delta, 64)
    margin = (delta + slack_int) * 64.0
    for factor in (1.0000001, 1.01, 3.0):
        tau = margin * factor
        if cid == "running-budget" and factor < 2:  # its bounds meet the arithmetic floor: it says which tau would do
            with pytest.raises(ValueError, match="too close"):
                get(cid, block=8).encode(x, dom, eps, tau=tau)
            continue
        _, y = _roundtrip(get(cid, block=8), x, dom, eps, tau)
        assert_both(x, y, dom, eps, tau)
    with pytest.raises(ValueError, match="tau"):
        get(cid, block=8).encode(x, dom, eps, tau=margin * 0.999)


@pytest.mark.parametrize("cid", CODECS)
def test_regions_of_one_value_of_equal_values_and_of_very_unequal_weights(cid):
    n = 90
    pts = np.random.default_rng(2).random((n, 2))
    w = np.full(n, 1e-4)
    w[::9] = 1e4
    w[5] = 0.0
    dom = Domain.pointcloud(pts, weights=w)
    labels = np.concatenate([[0], np.full(20, 1), np.full(29, 2), np.full(40, 3)])
    x = np.where(labels == 1, 0.37, np.random.default_rng(3).standard_normal(n))
    eps = 0.05
    tau = 0.5
    for params in ({}, {"early_share": 2.0} if cid == "running-budget" else {"tighten": 0}):
        _, y = _roundtrip(get(cid, regions="given", delta=0.0, **params), x, dom, eps, tau, labels=labels)
        assert_both(x, y, dom, eps, tau, labels=labels)


@pytest.mark.parametrize("cid", CODECS)
def test_a_constant_and_a_zero_field(cid):
    dom = Domain.grid((17, 9))
    for x in (np.zeros((17, 9)), np.full((17, 9), 3.25, dtype="float32")):
        _, y = _roundtrip(get(cid, block=4), x, dom, 1e-2, 1e-3)
        assert_both(x, y, dom, 1e-2, 1e-3, block=4)


@pytest.mark.parametrize("cid", CODECS)
def test_encoding_and_decoding_are_deterministic(cid):
    x = power_law_field(40, 2.0)
    dom = Domain.grid(x.shape)
    codec = get(cid, block=8)
    a = codec.encode(x, dom, 1e-3, tau=_tau(dom, 1e-3))
    b = get(cid, block=8).encode(x, dom, 1e-3, tau=_tau(dom, 1e-3))
    assert a.to_bytes() == b.to_bytes()
    assert codec.decode(a, dom).tobytes() == get(cid, block=8).decode(b, dom).tobytes()


@pytest.mark.parametrize("cid", CODECS)
def test_bad_arguments_are_refused(cid):
    x = power_law_field(16, 2.0)
    dom = Domain.grid(x.shape)
    with pytest.raises(ValueError, match="tau"):
        get(cid).encode(x, dom, 1e-2)
    with pytest.raises(ValueError, match="unknown"):
        get(cid, nonsense=1)
    with pytest.raises(ValueError, match="delta|eps"):
        get(cid).encode(x, dom, 1e-2, tau=1.0, delta=1.0)


def test_running_budget_parameters():
    codec = get("running-budget")
    assert codec.params["level_base"] == 2.0 and codec.params["early_share"] == 1.0
    for bad in ({"level_base": 1.0}, {"level_base": 0.5}, {"level_base": "2"}, {"early_share": 1.5},
                {"early_share": True}, {"base": "legendre"}):
        with pytest.raises(ValueError):
            get("running-budget", **bad)


def test_restore_parameters():
    assert get("restore").params["tighten"] == "auto" and get("restore").params["base"] == "lorenzo"
    assert get("restore", tighten=1.5).params["tighten"] == 1.5
    for bad in (-1, True, "none", 60, float("nan")):
        with pytest.raises(ValueError):
            get("restore", tighten=bad)


# running budget -----------------------------------------------------------------------------------------------------
def _reference_budget(x, dom, eps, tau, *, block, level_base, early_share, delta):
    """Section 5.2 written straight out on a 2D grid: weighted sums, the absolute value, levels rounded down."""
    lab, n_regions = regions_for(dom, "blocks", block)
    w = dom.weights()
    slack_val, slack_int = _slacks(x.dtype, float(x.min()), float(x.max()), eps, delta, int(np.bincount(lab).max()))
    total = np.bincount(lab, weights=w, minlength=n_regions)
    eps_q = eps - delta - slack_val
    tau_p = tau - (delta + slack_int) * total.max()
    n0, n1 = x.shape
    y = np.zeros((n0, n1))
    e = np.zeros(n_regions)
    levels = []
    for i in range(n0):
        for j in range(n1):
            f = i * n1 + j
            k = lab[f]
            left = w[(lab == k) & (np.arange(x.size) >= f)].sum()
            b = (tau_p - abs(e[k])) / left
            if early_share == 2.0 and left > total[k] / 2 and 2 * w[f] < left:
                b *= 2
            m = 0
            while eps_q * level_base**-m > min(eps_q, b):
                m += 1
            b = eps_q * level_base**-m
            p = (y[i - 1, j] if i else 0.0) + (y[i, j - 1] if j else 0.0) - (y[i - 1, j - 1] if i and j else 0.0)
            y[i, j] = p + 2 * b * np.rint((float(x[i, j]) - p) / (2 * b))
            e[k] += w[f] * (y[i, j] - float(x[i, j]))
            levels.append(m)
    return y.astype(x.dtype), np.array(levels)


@pytest.mark.parametrize("level_base,early_share", [(2.0, 1.0), (2.0, 2.0), (2.0**0.25, 1.0)])
def test_running_budget_is_the_rule_of_the_paper(level_base, early_share):
    x = power_law_field(20, 1.5)
    dom = Domain.grid(x.shape)
    eps, delta = 1e-2, 1e-8
    tau = 0.05 * eps * 64
    codec = get("running-budget", block=8, level_base=level_base, early_share=early_share, delta=delta, tighten=0)
    desc = codec.encode(x, dom, eps, tau=tau)
    y, levels = _reference_budget(
        x, dom, eps, tau, block=8, level_base=level_base, early_share=early_share, delta=delta
    )
    assert [n for n, _ in desc.streams] == ["levels", "residual"]
    assert [s["role"] for s in desc.header["streams"]] == ["side", "residual"]
    assert [s["coder"] for s in desc.header["streams"]] == ["ans-static", "ans-static"]
    params = desc.header["codec"]["params"]
    assert params["level_base"] == level_base and params["early_share"] == early_share
    np.testing.assert_allclose(codec.decode(desc, dom), y, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(decode_ints(desc.stream("levels"), x.size), levels)


def test_the_bound_never_falls_below_the_share_of_the_tolerance():
    """Under the paper's rule the remaining budget per remaining weight stays at least tau_p / W_k."""
    x = 50 * _noise((48, 48))
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    desc = get("running-budget", block=16, delta=0.0).encode(x, dom, eps, tau=0.01 * eps * 256)
    assert decode_ints(desc.stream("levels"), x.size).max() <= math.ceil(math.log2(100)) + 1


def test_the_signed_formula_ends_at_three_times_the_tolerance_and_the_absolute_value_holds():
    """Two values, weights 1 and 1e-3. The first takes its whole bound with one sign; the signed formula then hands the
    second the budget T - (-T) = 2 T, so the region ends at -3 T."""
    w = np.array([1.0, 1e-3])
    total_t, eps = 1e-3, 10.0

    def final_error(absolute):
        e = 0.0
        for i in range(2):
            b = min(eps, (total_t - (abs(e) if absolute else e)) / w[i:].sum())
            e -= w[i] * b  # the quantizer's worst case: the error is the bound, always with one sign
        return e

    assert final_error(absolute=False) == pytest.approx(-3 * total_t, rel=2e-3)
    assert abs(final_error(absolute=True)) <= total_t * (1 + 8 * EPS64)

    # the same region through the codec, with a field whose rounding errors reach their bound with one sign
    dom = Domain.pointcloud(np.array([[0.0, 0.0], [1.0, 1.0]]), weights=w)
    tau = total_t
    b0 = 2.0**-11  # the level under tau / W = 9.99e-4 when eps' is a power of two below 1
    x0 = b0 * (1 - 1e-6)
    for x1 in np.linspace(0.0, 4.0, 41):
        x = np.array([x0, x1])
        _, y = _roundtrip(get("running-budget", regions="given"), x, dom, eps, tau, labels=[0, 0])
        assert_both(x, y, dom, eps, tau, labels=[0, 0])


@pytest.mark.parametrize("kind", ["grid", "mesh"])
def test_cheaper_settings_hold_both_guarantees(kind):
    if kind == "grid":
        dom = Domain.grid((40, 33))
        x = _noise((40, 33))
    else:
        dom = mesh_domain()
        x = np.sin(3 * dom.points()[:, 0]) * np.cos(2 * dom.points()[:, 1])
    eps = 1e-3 * float(x.max() - x.min())
    tau = _tau(dom, eps)
    for base in (2.0, 1.5, 2.0**0.25, 7.0):
        for share in (1.0, 2.0):
            _, y = _roundtrip(get("running-budget", block=8, level_base=base, early_share=share), x, dom, eps, tau)
            assert_both(x, y, dom, eps, tau)


def test_a_level_base_too_coarse_for_float64_is_refused():
    x = _noise((16, 16))
    dom = Domain.grid(x.shape)
    with pytest.raises(ValueError, match="level_base"):
        get("running-budget", level_base=1e300, tighten=0).encode(x, dom, 1e-2, tau=1e-2)
    # the search passes over such bounds and keeps one at which no value needs a level
    codec = get("running-budget", level_base=1e300)
    desc, y = _roundtrip(codec, x, dom, 1e-2, 1e-2)
    assert not decode_ints(desc.stream("levels"), x.size).any()
    assert_both(x, y, dom, 1e-2, 1e-2, block=16)


# restore ------------------------------------------------------------------------------------------------------------
def _restored(desc, dtype):
    return EscapeCoder.decode(desc.stream("restored"), dtype)


def test_restore_stores_nothing_where_the_integral_holds():
    x = power_law_field(32, 2.0)
    dom = Domain.grid(x.shape)
    eps = 1e-2
    desc, y = _roundtrip(get("restore", tighten=0), x, dom, eps, tau=eps * 256 * 2)
    assert desc.stream("restored") == b"" and [n for n, _ in desc.streams][-1] == "restored"
    assert desc.header["codec"]["params"]["tighten"] == 0
    # one region out of tolerance: only its values are stored
    x = np.zeros((16, 32))
    x[:, 16:] = 0.6 * eps  # the quantizer rounds them to 0 or 2 eps, the zeros stay exact
    dom = Domain.grid(x.shape)
    tau = 0.1 * eps * 256
    desc, y = _roundtrip(get("restore", tighten=0), x, dom, eps, tau)
    idx, _ = _restored(desc, x.dtype)
    assert idx.size and (np.unravel_index(idx, x.shape)[1] >= 16).all()
    assert_both(x, y, dom, eps, tau, block=16)


def test_restore_takes_the_largest_contributions_first_and_stores_them_exactly():
    eps = 0.1
    x = (np.linspace(0.02, 0.09, 64).reshape(8, 8)).astype("float32")  # every value rounds down to 0
    dom = Domain.grid(x.shape)
    tau = 1.0
    desc, y = _roundtrip(get("restore", tighten=0, block=8), x, dom, eps, tau)
    idx, vals = _restored(desc, x.dtype)
    excess = x.astype("float64").sum()
    taken = np.sort(x.reshape(-1).astype("float64"))[::-1]
    count = int(np.flatnonzero(excess - np.cumsum(taken) <= tau)[0]) + 1
    assert idx.size == count
    np.testing.assert_array_equal(idx, np.arange(64 - count, 64))
    np.testing.assert_array_equal(vals, x.reshape(-1)[idx])
    assert y.reshape(-1)[idx].tobytes() == x.reshape(-1)[idx].tobytes()


def test_restore_never_restores_a_value_the_base_holds_exactly():
    x = _noise((48, 48), "float32", offset=3.0e4)  # at eps' / 16 the spacing of float32 makes the base escape values
    dom = Domain.grid(x.shape)
    eps = 0.05
    delta = _default_delta(eps, float(x.max() - x.min()))
    slack_val, slack_int = _slacks(x.dtype, float(x.min()), float(x.max()), eps, delta, 64)
    tau = (delta + slack_int) * 64 * 1.02
    desc, y = _roundtrip(get("restore", tighten=4, block=8), x, dom, eps, tau)
    assert_both(x, y, dom, eps, tau)
    esc, _ = EscapeCoder.decode(desc.stream("base.escapes"), x.dtype)
    idx, _ = _restored(desc, x.dtype)
    base = get("lorenzo")
    plain = base.decode(base.encode(x, dom, (eps - delta - slack_val) / 16), dom)
    assert esc.size and idx.size
    assert not np.intersect1d(idx, np.flatnonzero(plain == x)).size
    assert not np.intersect1d(idx, esc).size


def test_restore_auto_keeps_the_cheapest_bound_and_a_tie_keeps_the_smaller_one():
    x = power_law_field(48, 1.5)
    dom = Domain.grid(x.shape)
    eps = 1e-2
    tau = 0.01 * eps * 64
    steps = [g / 2 for g in range(17)]
    sizes = [get("restore", block=8, tighten=g).encode(x, dom, eps, tau=tau).payload_bits for g in steps]
    desc, y = _roundtrip(get("restore", block=8), x, dom, eps, tau)
    assert desc.payload_bits == min(sizes)
    assert desc.header["codec"]["params"]["tighten"] == steps[int(np.argmin(sizes))]
    assert_both(x, y, dom, eps, tau)
    zero = np.zeros((16, 16))
    flat = get("restore").encode(zero, Domain.grid(zero.shape), eps, tau=1.0)
    assert flat.header["codec"]["params"]["tighten"] == 0


def test_restore_over_another_base():
    x = power_law_field(32, 2.0)
    dom = Domain.grid(x.shape)
    eps = 1e-2
    tau = 0.01 * eps * 64
    codec = get("restore", base="legendre", base_params={"patch": 8}, block=8)
    desc, y = _roundtrip(codec, x, dom, eps, tau)
    assert_both(x, y, dom, eps, tau)
    assert desc.header["codec"]["params"]["base"] == "legendre"


# malformed streams --------------------------------------------------------------------------------------------------
def _rewrite(desc, dom, name, data=None, params=None):
    """The description with one stream replaced (None: removed) or with other codec params, header kept consistent."""
    h = desc.header
    streams = dict(desc.streams)
    specs = []
    for s in h["streams"]:
        payload = streams[s["name"]]
        if s["name"] == name:
            if data is None and params is None:
                continue
            payload = data if data is not None else payload
        specs.append(StreamSpec(s["name"], s["role"], s["coder"], s["count"], payload))
    return make_description(
        codec_id=h["codec"]["id"], params=params or h["codec"]["params"], domain=dom, dtype=h["value"]["dtype"],
        value_min=h["value"]["min"], value_max=h["value"]["max"], eps=h["bound"]["eps"],
        conservation=h["conservation"], streams=specs,
    )


def _encoded(cid, **params):
    x = power_law_field(16, 1.0)
    dom = Domain.grid(x.shape)
    codec = get(cid, block=8, **params)
    return codec, dom, codec.encode(x, dom, 1e-2, tau=1e-3)


def test_running_budget_refuses_malformed_streams():
    from teselado.entropy import encode_ints

    codec, dom, desc = _encoded("running-budget")
    bad = [
        _rewrite(desc, dom, "levels"),
        _rewrite(desc, dom, "residual"),
        _rewrite(desc, dom, "levels", encode_ints(np.full(256, -1))),
        _rewrite(desc, dom, "levels", encode_ints(np.full(256, 5000))),
        _rewrite(desc, dom, "levels", encode_ints(np.zeros(255, dtype=np.int64))),
        _rewrite(desc, dom, "residual", b"\x07\x01"),
        _rewrite(desc, dom, "", params=dict(desc.header["codec"]["params"], level_base=0.5)),
        _rewrite(desc, dom, "", params=dict(desc.header["codec"]["params"], delta=None)),
    ]
    for d in bad:
        with pytest.raises(DescriptionError):
            codec.decode(d, dom)
    with pytest.raises(DescriptionError, match="codec mismatch"):
        get("restore").decode(desc, dom)
    with pytest.raises(DescriptionError, match="domain"):
        codec.decode(desc, Domain.grid((8, 32)))


def test_restore_refuses_malformed_streams():
    codec, dom, desc = _encoded("restore", tighten=1)
    good = desc.header["codec"]["params"]
    past_the_end = EscapeCoder.encode([3, 4000], np.array([0.0, 0.0]))
    bad = [
        _rewrite(desc, dom, "restored"),
        _rewrite(desc, dom, "base.residual"),
        _rewrite(desc, dom, "restored", past_the_end),
        _rewrite(desc, dom, "restored", b"\x05\x02\x01"),
        _rewrite(desc, dom, "", params=dict(good, tighten="auto")),
        _rewrite(desc, dom, "", params=dict(good, delta=None)),
    ]
    for d in bad:
        with pytest.raises(DescriptionError):
            codec.decode(d, dom)
    with pytest.raises(DescriptionError, match="codec mismatch"):
        get("running-budget").decode(desc, dom)
