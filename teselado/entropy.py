"""Static-model asymmetric numeral system coding of integer symbols (constriction)."""
from __future__ import annotations

import constriction
import numpy as np

_model = constriction.stream.model
_stack = constriction.stream.stack


def _put_varint(out: bytearray, value: int) -> None:
    if value < 0:
        raise ValueError("varint value must be non-negative")
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def _get_varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("stream is truncated inside a varint")
        b = data[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint is too long")


def _zigzag(v: int) -> int:
    return (v << 1) if v >= 0 else ((-v) << 1) - 1


def _unzigzag(u: int) -> int:
    return (u >> 1) if not u & 1 else -((u + 1) >> 1)


def put_varint(out: bytearray, value: int) -> None:
    """Append an unsigned LEB128 varint (shared with the escape coder)."""
    _put_varint(out, value)


def get_varint(data: bytes, pos: int) -> tuple[int, int]:
    """Read an unsigned LEB128 varint; returns (value, next position)."""
    return _get_varint(data, pos)


def empirical_entropy_bits(symbols) -> float:
    """Total zeroth-order empirical entropy of the symbols, in bits (n times the per-symbol entropy)."""
    s = np.asarray(symbols).reshape(-1)
    if s.size == 0:
        return 0.0
    _, counts = np.unique(s, return_counts=True)
    p = counts / s.size
    return float(-(counts * np.log2(p)).sum())


def _count(s: np.ndarray):
    """``np.unique(s, return_inverse=True, return_counts=True)``, by counting when the symbols span a short range
    (several times faster: the adaptive residual coding encodes many candidate streams)."""
    lo, hi = int(s.min()), int(s.max())
    if hi - lo >= max(1024, 2 * s.size):
        return np.unique(s, return_inverse=True, return_counts=True)
    shifted = s - lo
    hist = np.bincount(shifted, minlength=hi - lo + 1)
    present = np.flatnonzero(hist)
    index = np.zeros(hist.size, dtype=np.int64)
    index[present] = np.arange(present.size)
    return present + lo, index[shifted], hist[present]


def encode_ints(symbols) -> bytes:
    """Encode int64 symbols with a static model and an ANS coder.

    Layout: varint number of distinct symbols (0 for an empty input, a single zero byte), zigzag varint of the smallest
    symbol and of each gap between consecutive distinct symbols, a varint count per distinct symbol, then the
    compressed words as uint32 little endian (none when only one symbol is distinct).
    """
    s = np.asarray(symbols).reshape(-1)
    if s.size and s.dtype.kind not in "iu":
        raise ValueError("symbols must be integers")
    s = s.astype(np.int64, copy=False)
    out = bytearray()
    if s.size == 0:
        _put_varint(out, 0)
        return bytes(out)
    values, inverse, counts = _count(s)
    _put_varint(out, int(values.size))
    vals = values.tolist()
    _put_varint(out, _zigzag(vals[0]))
    for a, b in zip(vals[:-1], vals[1:]):
        _put_varint(out, _zigzag(b - a))
    for c in counts.tolist():
        _put_varint(out, c)
    if values.size == 1:
        return bytes(out)
    probs = counts.astype(np.float64) / float(counts.sum())
    coder = _stack.AnsCoder()
    coder.encode_reverse(inverse.astype(np.int32).reshape(-1), _model.Categorical(probs, perfect=False))
    out += np.asarray(coder.get_compressed(), dtype="<u4").tobytes()
    return bytes(out)


def decode_ints(data: bytes, count: int) -> np.ndarray:
    """Decode ``count`` int64 symbols written by :func:`encode_ints`; raises ValueError on a corrupt stream."""
    data = bytes(data)
    count = int(count)
    n, pos = _get_varint(data, 0)
    if n == 0:
        if count != 0 or pos != len(data):
            raise ValueError("empty symbol stream does not match the expected count")
        return np.zeros(0, dtype=np.int64)
    vals = []
    u, pos = _get_varint(data, pos)
    cur = _unzigzag(u)
    vals.append(cur)
    for _ in range(n - 1):
        u, pos = _get_varint(data, pos)
        gap = _unzigzag(u)
        if gap <= 0:
            raise ValueError("symbol table is not strictly increasing")
        cur += gap
        vals.append(cur)
    counts = []
    for _ in range(n):
        c, pos = _get_varint(data, pos)
        counts.append(c)
    if sum(counts) != count:
        raise ValueError(f"symbol counts sum to {sum(counts)}, expected {count}")
    if min(vals) < -(2**63) or max(vals) >= 2**63:
        raise ValueError("symbol table leaves the int64 range")
    table = np.array(vals, dtype=np.int64)
    if n == 1:
        if pos != len(data):
            raise ValueError("unexpected bytes after a single-symbol table")
        return np.full(count, table[0], dtype=np.int64)
    rest = data[pos:]
    if len(rest) % 4:
        raise ValueError("compressed words are not a multiple of 4 bytes")
    words = np.frombuffer(rest, dtype="<u4").astype(np.uint32)
    probs = np.array(counts, dtype=np.float64) / float(count)
    coder = _stack.AnsCoder(words)
    try:
        idx = coder.decode(_model.Categorical(probs, perfect=False), count)
    except Exception as exc:  # constriction raises on a stream that runs out of words
        raise ValueError(f"corrupt entropy stream: {exc}") from exc
    if not coder.is_empty():
        raise ValueError("entropy stream is corrupt: words left over after decoding")
    return table[np.asarray(idx, dtype=np.int64)]
