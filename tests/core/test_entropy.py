import numpy as np
import pytest

from teselado.entropy import decode_ints, empirical_entropy_bits, encode_ints


def _roundtrip(s):
    s = np.asarray(s, dtype=np.int64)
    data = encode_ints(s)
    out = decode_ints(data, s.size)
    assert out.dtype == np.int64
    assert np.array_equal(out, s)
    return data


def test_empty():
    data = encode_ints(np.array([], dtype=np.int64))
    assert data == b"\x00"
    assert decode_ints(data, 0).size == 0
    assert empirical_entropy_bits(np.array([], dtype=np.int64)) == 0.0


def test_one_symbol_table_only():
    data = _roundtrip(np.full(1000, -7))
    assert len(data) < 12  # a table, no words
    _roundtrip([5])


def test_two_symbols_and_mixtures():
    _roundtrip([0, 1, 1, 0, 1])
    rng = np.random.default_rng(0)
    _roundtrip(rng.integers(-50, 50, size=5000))
    _roundtrip(np.concatenate([rng.integers(-3, 3, 1000), rng.integers(10**6, 10**6 + 5, 100)]))


def test_geometric_laplacian_uniform_round_trip():
    rng = np.random.default_rng(1)
    _roundtrip(rng.geometric(0.2, size=20000) - 1)
    _roundtrip(np.rint(rng.laplace(0, 4.0, size=10**5)).astype(np.int64))
    _roundtrip(rng.integers(0, 2**16, size=100000))


def test_payload_within_one_percent_of_entropy():
    rng = np.random.default_rng(2)
    s = np.rint(rng.laplace(0, 5.0, size=10**5)).astype(np.int64)
    data = encode_ints(s)
    h = empirical_entropy_bits(s) / 8.0
    assert len(data) <= h * 1.01 + 64
    assert len(data) >= h * 0.99 - 64  # a static model cannot beat the empirical entropy by a margin


def test_deterministic_bytes():
    s = np.rint(np.random.default_rng(3).laplace(0, 3.0, size=5000)).astype(np.int64)
    assert encode_ints(s) == encode_ints(s.copy())


def test_very_large_symbol_gaps():
    big = 2**40
    s = np.array([-big, 0, big, -big, big, 0, 0, 1, -big + 1], dtype=np.int64)
    _roundtrip(s)
    extreme = np.array([-(2**62), 2**62, 2**62, -(2**62), 3], dtype=np.int64)
    _roundtrip(extreme)
    ints = np.iinfo(np.int64)
    _roundtrip(np.array([ints.min, ints.max, ints.min, 0], dtype=np.int64))


def test_truncated_or_extended_stream_raises():
    s = np.rint(np.random.default_rng(4).laplace(0, 3.0, size=5000)).astype(np.int64)
    data = encode_ints(s)
    for cut in (1, 3, 4, 8, 40, len(data) - 1):
        with pytest.raises(ValueError):
            decode_ints(data[:-cut], s.size)
    with pytest.raises(ValueError):
        decode_ints(data + b"\x00\x00\x00\x00", s.size)
    with pytest.raises(ValueError):
        decode_ints(data, s.size + 1)
    with pytest.raises(ValueError):
        decode_ints(b"", 0)
    with pytest.raises(ValueError):
        decode_ints(b"\x80", 3)  # a varint that never ends


def test_empirical_entropy_bits():
    assert np.isclose(empirical_entropy_bits(np.array([0, 1] * 8)), 16.0)
    assert empirical_entropy_bits(np.zeros(10, dtype=np.int64)) == 0.0
