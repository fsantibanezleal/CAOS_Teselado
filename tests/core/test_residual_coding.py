"""The residual coding: plain and adaptive payloads, the class tree, its map and the refusal of bad bytes."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from teselado.domain import Domain
from teselado.entropy import encode_ints
from teselado.residual_coding import CLASSES, class_map, decode_codes, encode_codes, scan_layout, value_bits
from teselado.tree import point_order


def _mixed(shape, seed=0):
    """Codes whose spread differs by region: quiet on one half, loud on the other."""
    rng = np.random.default_rng(seed)
    out = rng.integers(-1, 2, size=shape).astype(np.int64)
    n = shape[0] // 2
    out[n:] = rng.integers(-30, 31, size=out[n:].shape)
    return out.reshape(-1)


def _perm(n, seed=1):
    return ((n,), np.random.default_rng(seed).permutation(n))


LAYOUTS = [
    ((64, 48), None), ((37, 53), None), ((3, 3), None), ((1, 1), None), ((1,), None), ((9,), None),
    ((5000,), None), _perm(300), ((20, 33, 17), None), ((2, 3, 2), None),
]


def _plain_symbols(codes, layout, differences):
    shape, perm = layout
    if not differences:
        return codes
    a = (codes if perm is None else codes[perm]).reshape(shape)
    for axis in range(a.ndim):
        a = np.diff(a, axis=axis, prepend=0)
    return a.reshape(-1)


@pytest.mark.parametrize("differences", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS, ids=lambda v: str(v[0]))
def test_round_trip_and_never_longer_than_plain(layout, differences):
    n = int(np.prod(layout[0]))
    rng = np.random.default_rng(n)
    for codes in (
        _mixed((n,)), np.full(n, 7, dtype=np.int64), np.zeros(n, dtype=np.int64),
        rng.integers(-3, 4, n), np.cumsum(rng.integers(-2, 3, n)),
    ):
        coder, plain = encode_codes(codes, layout, differences=differences, mode="plain")
        assert coder == "ans-static" and plain == encode_ints(_plain_symbols(codes, layout, differences))
        coder, data = encode_codes(codes, layout, differences=differences, mode="adaptive")
        assert len(data) <= len(plain)
        assert (coder == "ans-classes") == (data[:1] == b"\x00")
        for payload in (plain, data):
            back = decode_codes(payload, layout, differences=differences)
            assert back.dtype == np.int64 and np.array_equal(back, codes)


@pytest.mark.parametrize("differences", [False, True])
@pytest.mark.parametrize("layout", [((40, 40), None), ((700,), None), ((8, 9, 10), None)], ids=lambda v: str(v[0]))
def test_codes_at_the_limits_of_int64(layout, differences):
    n = int(np.prod(layout[0]))
    top = np.iinfo(np.int64)
    codes = np.random.default_rng(2).choice(np.array([top.min, top.max, 0, -1, 1], dtype=np.int64), n)
    for mode in ("plain", "adaptive"):
        _, data = encode_codes(codes, layout, differences=differences, mode=mode)
        assert np.array_equal(decode_codes(data, layout, differences=differences), codes)


def test_empty_array_keeps_the_empty_stream():
    for mode in ("plain", "adaptive"):
        coder, data = encode_codes(np.zeros(0, np.int64), ((0,), None), differences=False, mode=mode)
        assert (coder, data) == ("ans-static", encode_ints([]))
        assert decode_codes(data, ((0,), None), differences=False).size == 0


@pytest.mark.parametrize("differences", [False, True])
def test_classes_beat_one_table_where_the_statistics_change(differences):
    layout = ((128, 96), None)
    codes = _mixed(layout[0])
    _, plain = encode_codes(codes, layout, differences=differences, mode="plain")
    coder, data = encode_codes(codes, layout, differences=differences, mode="adaptive")
    assert coder == "ans-classes" and len(data) < 0.85 * len(plain)


def test_one_table_over_the_other_symbols():
    rng = np.random.default_rng(4)
    codes = np.cumsum(rng.integers(-1, 2, 6000))  # a walk: the differences are far cheaper than the codes
    layout = ((6000,), None)
    coder, data = encode_codes(codes, layout, differences=False, mode="adaptive")
    assert coder == "ans-classes" and data[1] == 1
    assert np.array_equal(decode_codes(data, layout, differences=False), codes)


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="residual_coding"):
        encode_codes(np.zeros(4, np.int64), ((4,), None), differences=False, mode="best")


def test_scan_layout_of_grids_and_meshes():
    assert scan_layout(Domain.grid((5, 7))) == ((5, 7), None)
    pts = np.random.default_rng(0).random((100, 2))
    dom = Domain.pointcloud(pts)
    shape, perm = scan_layout(dom)
    assert shape == (100,) and np.array_equal(perm, point_order(dom))
    codes = _mixed((100,))
    for differences in (False, True):
        _, data = encode_codes(codes, (shape, perm), differences=differences, mode="adaptive")
        assert np.array_equal(decode_codes(data, (shape, perm), differences=differences), codes)


def test_two_processes_give_the_same_bytes():
    prog = (
        "import hashlib,numpy as np; from teselado.residual_coding import encode_codes;"
        "r=np.random.default_rng(9); c=r.integers(-1,2,(90,70)); c[40:]*=17;"
        "print(hashlib.sha256(encode_codes(c.reshape(-1),((90,70),None),differences=False,mode='adaptive')[1])"
        ".hexdigest())"
    )
    out = {subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, check=True).stdout
           for _ in range(2)}
    assert len(out) == 1


# the class map ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("layout", [((128, 96), None), ((3000,), None), ((40, 24, 36), None), _perm(2000),
                                    ((37, 53), None)], ids=lambda v: str(v[0]))
def test_class_map_leaves_tile_the_layout_and_match_the_encoder(layout):
    shape, perm = layout
    n = int(np.prod(shape))
    scan = _mixed(shape) if len(shape) > 1 else _mixed((n,))
    codes = scan if perm is None else scan[np.argsort(perm)]
    coder, data = encode_codes(codes, layout, differences=False, mode="adaptive")
    info = class_map(data, layout)
    assert coder == "ans-classes" and info["differences"] is False and info["n_classes"] > 1
    leaves = info["leaves"]
    d = len(shape)
    assert leaves.dtype == np.int32 and leaves.shape[1] == d + 2
    cover = np.zeros(shape, dtype=np.int64)
    cls = np.zeros(shape, dtype=np.int64)
    for row in leaves:
        box = tuple(slice(int(s), int(s) + int(row[d])) for s in row[:d])
        assert all(int(s) % int(row[d]) == 0 for s in row[:d])
        cover[box] += 1
        cls[box] = row[d + 1]
    assert (cover == 1).all()
    assert set(leaves[:, d + 1].tolist()) == set(range(info["n_classes"]))
    # classes are numbered by first appearance, and the loud half is not coded under the quiet half's class
    first = [int(leaves[:, d + 1].tolist().index(k)) for k in range(info["n_classes"])]
    assert first == sorted(first)
    bits = value_bits(data, layout, differences=False)
    assert bits.shape == (n,) and (bits >= 0).all() and bits.sum() / 8 <= len(data)
    scan_bits = (bits if perm is None else bits[perm]).reshape(shape)
    h = shape[0] // 2
    assert scan_bits[h:].mean() > 2 * scan_bits[:h].mean()
    quiet, loud = np.bincount(cls[:h].reshape(-1)).argmax(), np.bincount(cls[h:].reshape(-1)).argmax()
    assert quiet != loud


def test_class_map_of_the_plain_and_one_table_forms():
    layout = ((6000,), None)
    codes = np.cumsum(np.random.default_rng(4).integers(-1, 2, 6000))
    _, plain = encode_codes(codes, layout, differences=False, mode="plain")
    assert class_map(plain, layout) is None
    assert class_map(encode_ints([]), ((0,), None)) is None
    _, data = encode_codes(codes, layout, differences=False, mode="adaptive")
    assert class_map(data, layout) == {"differences": True, "n_classes": 1}


# malformed payloads -------------------------------------------------------------------------------------------------
def _classed(layout=((96, 64), None)):
    codes = _mixed(layout[0])
    coder, data = encode_codes(codes, layout, differences=False, mode="adaptive")
    assert coder == "ans-classes" and data[2] > 1
    return codes, layout, data


@pytest.mark.parametrize("edit", [
    lambda d: d[:1] + bytes([2]) + d[2:],  # a format bit that is not defined
    lambda d: d[:2] + bytes([0]) + d[3:],  # no class
    lambda d: d[:2] + bytes([65]) + d[3:],  # too many classes
    lambda d: d[:2] + bytes([d[2] + 1]) + d[3:],  # a class with no symbol
    lambda d: d[:-4],  # a truncated block
    lambda d: d + b"\x00\x00\x00\x00",  # an overlong block
    lambda d: d[:3] + b"\x00" + d[4:],  # an empty flag block: the tree does not end
    lambda d: d[:2],
], ids=["format", "no-class", "too-many", "empty-class", "truncated", "overlong", "no-tree", "header-only"])
def test_a_malformed_payload_raises(edit):
    _, layout, data = _classed()
    bad = edit(data)
    for call in (lambda: decode_codes(bad, layout, differences=False), lambda: class_map(bad, layout)):
        with pytest.raises(ValueError):
            call()


def test_a_wrong_symbol_count_raises():
    _, _, data = _classed()
    for shape in ((96, 65), (96, 32), (6, 6)):
        for call in (lambda s=shape: decode_codes(data, (s, None), differences=False),
                     lambda s=shape: class_map(data, (s, None))):
            with pytest.raises(ValueError):
                call()


def test_random_damage_is_refused_or_keeps_the_length():
    codes, layout, data = _classed()
    rng = np.random.default_rng(6)
    damaged = [data[: int(rng.integers(0, len(data)))] for _ in range(500)]
    for _ in range(500):
        b = bytearray(data)
        for _ in range(int(rng.integers(1, 4))):
            i = int(rng.integers(0, len(b) if rng.random() < 0.5 else min(len(b), 64)))
            b[i] ^= int(rng.integers(1, 256))
        damaged.append(bytes(b))
    for bad in damaged:
        for call in (lambda: decode_codes(bad, layout, differences=False), lambda: class_map(bad, layout)):
            try:
                out = call()
            except ValueError:
                continue
            if isinstance(out, np.ndarray):
                assert out.size == codes.size


def test_the_class_counts_are_the_documented_ones():
    assert CLASSES == (2, 4, 8)
