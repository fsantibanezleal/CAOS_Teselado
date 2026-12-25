"""``teselado.offsets``: the count, the table, the region errors, the existence of a conserving offset, the choice and
the stream of the indices."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from helpers import mesh_domain

from teselado import offsets as O
from teselado.certify import regions_for
from teselado.description import DescriptionError
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.tree import point_order


def test_the_module_imports_without_torch():
    code = "import sys, teselado.offsets; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_count_and_table():
    assert O.offset_count(1.0, 100.0, 1.0) == 101
    assert O.offset_count(1.0, 100.0, 1.5) == 67
    assert O.offset_count(1.0, 1.0, 2.0) == 1
    for k in (1, 2, 5, 8, 125):
        t = O.offset_table(0.5, k)
        assert t.dtype == np.float64 and t.size == k and t[k // 2] == 0.0
        assert np.array_equal(t, (np.arange(k) - k // 2) * 0.5 / k)


def _errors_by_loop(r, w, labels, n_regions, step, k):
    table = O.offset_table(step, k)
    out = np.zeros((n_regions, k))
    for j in range(k):
        e = step * np.rint((r - table[j]) / step) + table[j] - r
        for i in range(r.size):
            out[labels[i], j] += w[i] * e[i]
    return out


@pytest.mark.parametrize("cells", [None, 50])
def test_region_errors_equal_a_direct_loop(monkeypatch, cells):
    if cells:
        monkeypatch.setattr(O, "BLOCK_CELLS", cells)  # many small blocks
    rng = np.random.default_rng(1)
    r, w = rng.standard_normal(500), rng.uniform(0.1, 10, 500)
    labels = rng.integers(0, 7, 500)
    got = O.region_errors(r, w, labels, 8, 0.3, 11)  # region 7 is empty
    np.testing.assert_allclose(got, _errors_by_loop(r, w, labels, 8, 0.3, 11), rtol=0, atol=1e-10)


def _region(trial, rng):
    n = int(rng.integers(1, 301))
    s = 10.0 ** rng.uniform(-4, 3)
    kind = trial % 6
    if kind == 0:
        x = rng.normal(size=n) * s * 10 ** rng.uniform(-3, 3)
    elif kind == 1:
        x = np.full(n, rng.normal() * s * 5)  # constant region
    elif kind == 2:
        x = rng.integers(0, 4, n) * s / 2 + round(rng.normal() * 3) * s  # ties at half a step
    elif kind == 3:
        x = np.linspace(0, s * rng.uniform(0, 4), n)
    elif kind == 4:
        x = rng.choice([0.0, rng.uniform(0, s)], n)
    else:
        x = np.cumsum(rng.normal(size=n)) * s * 0.05
    x = x.astype(np.float32 if trial % 4 < 2 else np.float64).astype(np.float64)
    w = np.ones(n) if trial % 3 == 0 else 10 ** rng.uniform(-4, 4, n)
    return x, w, s


def test_a_conserving_offset_exists_for_every_region():
    rng = np.random.default_rng(7)
    none = 0
    for trial in range(6000):
        x, w, s = _region(trial, rng)
        big = float(w.sum())
        tau_p = s * big / 2 * 10 ** rng.uniform(-2.3, 0)
        k = O.offset_count(s / 2, big, tau_p)
        e = O.region_errors(x, w, np.zeros(x.size, dtype=np.int64), 1, s, k)
        none += int(not (np.abs(e) <= tau_p).any())
    assert none == 0


@pytest.mark.parametrize("k", [3, 8, 125])
def test_the_count_is_tight(k):
    s, n = 0.7, 17
    w = np.ones(n)
    value = s / (2 * k)  # the K errors of equal values are then at odd multiples of s / (2 K)
    tau = 0.999 * s * w.sum() / (2 * k)
    e = O.region_errors(np.full(n, value), w, np.zeros(n, dtype=np.int64), 1, s, k)
    assert not (np.abs(e) <= tau).any()
    with pytest.raises(ValueError, match="region 0"):
        O.choose(np.full(n, value), w, np.zeros(n, dtype=np.int64), 1, s, k, tau)


# the symbols that change --------------------------------------------------------------------------------------------
def _symbols(q, layout):
    if layout is None:
        return q.copy()
    shape, perm = layout
    r = (q if perm is None else q[perm]).reshape(shape)
    for axis in range(r.ndim):
        r = np.diff(r, axis=axis, prepend=0)
    return r.reshape(-1)


def _layouts():
    mesh = mesh_domain(9)
    cloud = Domain.pointcloud(np.random.default_rng(2).random((90, 3)))
    return {
        "codes": (60, None),
        "grid1": (40, ((40,), None)),
        "grid2": (35, ((5, 7), None)),
        "grid3": (60, ((3, 4, 5), None)),
        "mesh": (mesh.n_values, ((mesh.n_values,), point_order(mesh))),
        "cloud": (90, ((90,), point_order(cloud))),
    }


@pytest.mark.parametrize("name", list(_layouts()))
def test_the_changed_symbols_equal_a_full_recomputation(name):
    n, layout = _layouts()[name]
    rng = np.random.default_rng(4)
    for trial in range(30):
        labels = rng.integers(0, int(rng.integers(1, 6)), n)  # any labelling, not boxes
        k = labels[int(rng.integers(n))]
        members = np.flatnonzero(labels == k)
        q = rng.integers(-9, 9, n)
        cands = rng.integers(-9, 9, (4, members.size))
        where, sym = O.changed_symbols(q, members, cands, layout)
        assert sym.shape == (4, where.size) and np.unique(where).size == where.size
        now = _symbols(q, layout)
        for c in range(4):
            other = q.copy()
            other[members] = cands[c]
            full = _symbols(other, layout)
            assert np.array_equal(sym[c], full[where])
            assert np.isin(np.flatnonzero(full != now), where).all()


def test_the_dense_box_gives_the_same_change_as_a_full_recomputation():
    rng = np.random.default_rng(8)
    for shape in ((40,), (9, 11), (6, 7, 5)):
        n = int(np.prod(shape))
        blocks, _ = regions_for(Domain.grid(shape), "blocks", 4)
        for labels in (blocks, rng.integers(0, 3, n)):
            members = np.flatnonzero(labels == labels[int(rng.integers(n))])
            q = rng.integers(-9, 9, n)
            cands = rng.integers(-9, 9, (3, members.size))
            box = O._box(members, shape)
            if box is None:
                continue
            sym = O._box_symbols(q, cands, box)
            now = _symbols(q, (shape, None))
            for c in range(3):
                other = q.copy()
                other[members] = cands[c]
                full = _symbols(other, (shape, None))
                # the box is a set of symbols of the grid: its change is the change of the whole field
                assert sym[c].sum() - O._box_symbols(q, q[members][None], box)[0].sum() == full.sum() - now.sum()
                assert np.abs(sym[c]).sum() - np.abs(O._box_symbols(q, q[members][None], box)[0]).sum() == (
                    np.abs(full).sum() - np.abs(now).sum())


@pytest.mark.parametrize("shape, block", [((48, 64), 8), ((12, 16, 20), 4), ((300,), 16)])
def test_the_dense_box_chooses_as_the_gathers_do(monkeypatch, shape, block):
    r, w, labels, n_regions, step, k, tau, lay = _setup(shape=shape, block=block)
    dense = O.choose(r, w, labels, n_regions, step, k, tau, layout=lay)
    monkeypatch.setattr(O, "_box", lambda members, shape: None)
    gathered = O.choose(r, w, labels, n_regions, step, k, tau, layout=lay)
    a = _payload(dense, r, labels, step, k, lay)
    b = _payload(gathered, r, labels, step, k, lay)
    assert abs(a - b) <= 1e-3 * b  # the same costs up to a constant: only the order of a float sum can differ


# the choice ---------------------------------------------------------------------------------------------------------
def _setup(seed=3, shape=(48, 64), block=8):
    dom = Domain.grid(shape)
    g = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    r = np.sin(5 * g[0]) + np.cos(3 * g[-1]) + 0.02 * np.random.default_rng(seed).standard_normal(shape)
    labels, n_regions = regions_for(dom, "blocks", block)
    w = dom.weights()
    eps_q = 0.01
    big = float(np.bincount(labels, weights=w).max())
    tau = 0.01 * eps_q * big
    k = O.offset_count(eps_q, big, tau)
    return r.reshape(-1), w, labels, n_regions, 2 * eps_q, k, tau, (shape, None)


def _payload(j, r, labels, step, k, layout):
    q = np.rint((r - O.offset_table(step, k)[j][labels]) / step).astype(np.int64)
    return len(encode_ints(_symbols(q, layout))) + len(O.offsets_stream(j, k).data)


@pytest.mark.parametrize("layout", [True, False])
def test_every_chosen_offset_conserves_and_the_rate_choice_codes_fewer_bytes(layout):
    r, w, labels, n_regions, step, k, tau, shape = _setup()
    lay = shape if layout else None
    e = O.region_errors(r, w, labels, n_regions, step, k)
    rate = O.choose(r, w, labels, n_regions, step, k, tau, layout=lay)
    near = O.choose(r, w, labels, n_regions, step, k, tau, layout=lay, choice="smallest-error")
    for j in (rate, near):
        assert j.dtype == np.int64 and j.shape == (n_regions,) and j.min() >= 0 and j.max() < k
        assert (np.abs(e[np.arange(n_regions), j]) <= tau).all()
    assert np.array_equal(near, np.argmin(np.abs(e), axis=1))  # the lowest index on a tie
    assert _payload(rate, r, labels, step, k, lay) < _payload(near, r, labels, step, k, lay)
    assert np.array_equal(rate, O.choose(r, w, labels, n_regions, step, k, tau, layout=lay))


def test_without_a_tolerance_every_offset_is_a_candidate():
    r, w, labels, n_regions, step, k, tau, lay = _setup()
    free = O.choose(r, w, labels, n_regions, step, k, None, layout=lay)
    held = O.choose(r, w, labels, n_regions, step, k, tau, layout=lay)
    assert free.min() >= 0 and free.max() < k
    assert _payload(free, r, labels, step, k, lay) <= _payload(held, r, labels, step, k, lay)


def _centred(e, k, tau):
    """Every region on its candidate closest to the centre of the grid, the lowest index on a tie."""
    ok = np.ones_like(e, dtype=bool) if tau is None else np.abs(e) <= tau
    far = np.where(ok, np.abs(np.arange(k) - k // 2), k)
    return np.argmin(far, axis=1).astype(np.int64)


@pytest.mark.parametrize("seed, shape, block", [(3, (48, 64), 8), (5, (48, 64), 8), (3, (12, 16, 20), 4),
                                                (3, (300,), 16)])
@pytest.mark.parametrize("layout", [True, False])
@pytest.mark.parametrize("held", [True, False])
def test_the_rate_choice_never_codes_more_than_the_centre_of_the_grid(seed, shape, block, layout, held):
    r, w, labels, n_regions, step, k, tau, lay = _setup(seed=seed, shape=shape, block=block)
    lay, tau = lay if layout else None, tau if held else None
    j = O.choose(r, w, labels, n_regions, step, k, tau, layout=lay)
    centre = _centred(O.region_errors(r, w, labels, n_regions, step, k), k, tau)
    if not held:
        assert (centre == k // 2).all()  # the codes of the base at the same bound
    assert _payload(j, r, labels, step, k, lay) <= _payload(centre, r, labels, step, k, lay)


def test_unknown_choice_is_refused():
    r, w, labels, n_regions, step, k, tau, lay = _setup()
    with pytest.raises(ValueError, match="offset_choice"):
        O.choose(r, w, labels, n_regions, step, k, tau, choice="nope")


# the stream ---------------------------------------------------------------------------------------------------------
def test_packed_indices_are_most_significant_bit_first():
    assert O.pack_offsets(np.array([4, 1, 2]), 5) == bytes([0b10000101, 0b00000000])
    assert O.pack_offsets(np.zeros(4, dtype=np.int64), 1) == b""


@pytest.mark.parametrize("k", [1, 2, 3, 125, 4096, 4097])
def test_packed_indices_round_trip(k):
    j = np.random.default_rng(k).integers(0, k, 101)
    data = O.pack_offsets(j, k)
    assert len(data) == -(-101 * (k - 1).bit_length() // 8)
    got = O.unpack_offsets(data, 101, k)
    assert got.dtype == np.int64 and np.array_equal(got, j)


def test_packed_indices_are_refused_when_corrupt():
    data = O.pack_offsets(np.array([4, 1, 2]), 5)
    for bad, msg in ((bytes([0b11100101, 0]), "outside 0..4"), (data + b"\0", "bytes"), (data[:1], "bytes"),
                     (bytes([data[0], 1]), "padding")):
        with pytest.raises(DescriptionError, match=msg):
            O.unpack_offsets(bad, 3, 5)
    for bad in (encode_ints(np.array([4, 9, 2])), encode_ints(np.array([4, 2])), b"\x05"):
        with pytest.raises(DescriptionError):
            O.read_offsets(bad, "ans-static", 3, 5)
    with pytest.raises(DescriptionError, match="coder"):
        O.read_offsets(data, "zstd", 3, 5)


def test_the_stream_is_the_smaller_of_the_two_codings():
    same = np.full(400, 77, dtype=np.int64)
    spec = O.offsets_stream(same, 125)
    assert (spec.name, spec.role, spec.coder, spec.count) == ("offsets", "side", "ans-static", 400)
    assert np.array_equal(decode_ints(spec.data, 400), same)
    spread = np.arange(64, dtype=np.int64)
    spec = O.offsets_stream(spread, 125)
    assert spec.coder == "raw" and len(spec.data) == 56 < len(encode_ints(spread))
    assert np.array_equal(O.read_offsets(spec.data, spec.coder, 64, 125), spread)
