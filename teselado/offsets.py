"""Offsets of a uniform quantizer that hold the integral of a region (core module: numpy only).

A region holds the values ``r_i`` (a field, or a field minus the prediction a codec already coded) with weights
``w_i > 0`` of sum ``W``, and a uniform quantizer of step ``s`` is shifted by an offset ``o``:

    v_i(o) = s rint((r_i - o) / s) + o,    E(o) = sum_i w_i (v_i(o) - r_i).

With the K offsets ``o_j = (j - floor(K/2)) s / K``, j = 0..K-1, and ``K >= s W / (2 T)`` some j has
``|E(o_j)| <= T``. Proof. (a) The errors of one value over the K offsets are K points spaced ``s/K`` apart in
``[-s/2, s/2]``, so their mean is at most ``s/(2K)`` in magnitude, and the mean of ``E(o_j)`` at most ``W s/(2K) <= T``:
the ``E(o_j)`` are neither all above ``T`` nor all below ``-T``. (b) From ``o_j`` to ``o_{j+1}`` (cyclically, ``o + s``
giving the errors of ``o``) the error of a value rises by ``s/K`` or falls by ``s - s/K``, so ``E`` rises by at most
``W s/K <= 2T``. (c) If no ``|E(o_j)| <= T``, by (a) some ``E`` lies below ``-T`` and some above ``T``, so round the
cycle one step goes from below ``-T`` to above ``T``: a rise above ``2T``, against (b).

The constant is tight: in a region of equal values the ``E(o_j)`` are spaced ``W s/K``, and a spacing above ``2T`` can
straddle the band. With ``s = 2 eps`` the count is therefore about ``eps W / T``.

Which of the conserving offsets of a region is taken is a free choice of the encoder (:func:`choose`): the decoder
reads only K and the indices.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from teselado.description import DescriptionError, StreamSpec
from teselado.entropy import decode_ints, encode_ints

BLOCK_CELLS = 1 << 20  # values times offsets evaluated at once (about 32 MB with the temporaries)
CHOICES = ("rate", "smallest-error")
_CAP = 255  # symbol magnitudes above it are priced as the cap plus the bits of the excess
_SMOOTH_SYMBOL = 0.05
_SMOOTH_INDEX = 0.02
_MAX_PASSES = 4
_MIN_GAIN = 5e-4
DENSE_FILL = 3  # a box of at most this many cells per member is evaluated densely
OFFSET_LIMIT = 65536  # the largest offset count an encoder writes and a decoder reads


def offset_count(eps_q: float, w_max: float, tau_p: float) -> int:
    """``floor(eps_q w_max / tau_p) + 1``: a number of offsets of step ``2 eps_q`` that holds every region of weight at
    most ``w_max`` within ``tau_p``."""
    return int(math.floor(eps_q * w_max / tau_p)) + 1


def offset_of(step: float, k: int, j) -> np.ndarray:
    """The offsets ``(j - floor(K/2)) step / K`` of the indices ``j`` (float64), bit for bit the entries of
    :func:`offset_table` without building it."""
    return (np.asarray(j, dtype=np.int64) - k // 2) * float(step) / k


def offset_table(step: float, k: int) -> np.ndarray:
    """The K offsets ``(j - floor(K/2)) step / K`` (float64, multiplied then divided): centred, and one of them is 0."""
    return offset_of(step, k, np.arange(k))


def region_errors(r, w, labels, n_regions: int, step: float, k: int) -> np.ndarray:
    """``E_k(j) = sum_{i in k} w_i (step rint((r_i - o_j) / step) + o_j - r_i)`` as an (R, K) array.

    The values are evaluated in blocks, so the memory beyond the result stays under about 64 MB.
    """
    r = np.asarray(r, dtype=np.float64).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    table = offset_table(step, k)
    order = np.argsort(labels, kind="stable")
    block = max(1, BLOCK_CELLS // k)
    out = np.zeros((n_regions, k))
    for a in range(0, order.size, block):
        sel = order[a : a + block]
        lab = labels[sel]
        v = r[sel][:, None]
        e = step * np.rint((v - table) / step) + table - v
        e *= w[sel][:, None]
        starts = np.flatnonzero(np.diff(lab, prepend=-1))
        out[lab[starts]] += np.add.reduceat(e, starts, axis=0)
    return out


# the symbols that change ----------------------------------------------------------------------------------------------
def _symbols(q: np.ndarray, shape) -> np.ndarray:
    """The integer differences of the codes (in scan order) along every axis of ``shape``."""
    g = q.reshape(shape)
    for axis in range(g.ndim):
        g = np.diff(g, axis=axis, prepend=0)
    return g.reshape(-1)


def _affected(members: np.ndarray, shape, local: np.ndarray):
    """The symbols that depend on the codes at ``members`` (scan positions), and where each of their terms comes from.

    A difference along every axis makes the symbol at x the sum over the corners c in {0,1}^d of
    ``(-1)^|c| q[x - c]``. Returns ``(where, terms)``: the scan positions of those symbols and, per corner,
    ``(sign, source position, inside the grid, index of the source among the members or -1)``. ``local`` is a scratch
    array of -1 with one entry per value.
    """
    coords = np.array(np.unravel_index(members, shape))
    corners = np.array(np.unravel_index(np.arange(2 ** len(shape)), (2,) * len(shape))).T
    limit = np.array(shape)[:, None]
    hits = []
    for c in corners:
        x = coords + c[:, None]
        x = x[:, (x < limit).all(axis=0)]
        hits.append(np.ravel_multi_index(tuple(x), shape))
    where = np.unique(np.concatenate(hits))
    at = np.array(np.unravel_index(where, shape))
    local[members] = np.arange(members.size)
    terms = []
    for c in corners:
        x = at - c[:, None]
        inside = (x >= 0).all(axis=0)
        src = np.ravel_multi_index(tuple(np.maximum(x, 0)), shape)
        terms.append((-1 if int(c.sum()) % 2 else 1, src, inside, np.where(inside, local[src], -1)))
    local[members] = -1
    return where, terms


def _new_symbols(q: np.ndarray, cands: np.ndarray, where: np.ndarray, terms) -> np.ndarray:
    """The symbols at ``where`` for every candidate row of codes of the members, the other codes being ``q``."""
    fixed = np.zeros(where.size, dtype=np.int64)
    for sign, src, inside, own in terms:
        other = inside & (own < 0)
        fixed[other] += sign * q[src[other]]
    out = np.repeat(fixed[None, :], cands.shape[0], axis=0)
    for sign, _, _, own in terms:
        at = np.flatnonzero(own >= 0)
        out[:, at] += sign * cands[:, own[at]]
    return out


def _box(members: np.ndarray, shape):
    """The dense box that holds every symbol depending on the codes at ``members`` (scan positions), or None when the
    members fill too little of it for a dense evaluation to pay off.

    Returns ``(dims, source, at)``: the dims of the box of codes, which starts one layer before the members along every
    axis and ends one layer after them (inside the grid), the scan position of each of its cells (-1 before the grid,
    where the codes are zero) and the cell of every member.
    """
    coords = np.array(np.unravel_index(members, shape))
    lo = coords.min(axis=1)
    top = np.minimum(coords.max(axis=1) + 1, np.array(shape) - 1)
    dims = tuple(int(n) for n in top - lo + 2)
    if math.prod(dims) > DENSE_FILL * members.size + 64:
        return None
    mesh = np.meshgrid(*[np.arange(a - 1, b + 1) for a, b in zip(lo, top)], indexing="ij", sparse=True)
    inside = True
    source = 0
    for axis, x in enumerate(mesh):
        inside = inside & (x >= 0)
        source = source * shape[axis] + x
    source = np.where(inside, source, -1).reshape(-1)
    return dims, source, np.ravel_multi_index(tuple(coords - lo[:, None] + 1), dims)


def _box_symbols(q: np.ndarray, cands: np.ndarray, box) -> np.ndarray:
    """The symbols of the box (C, cells after one difference per axis) for every candidate row of codes of the
    members. Cells that do not depend on the members have the same symbol in every row."""
    dims, source, at = box
    cells = np.where(source >= 0, q[source], 0)
    out = np.repeat(cells[None, :], cands.shape[0], axis=0)
    out[:, at] = cands
    out = out.reshape((cands.shape[0], *dims))
    for axis in range(1, out.ndim):
        out = np.diff(out, axis=axis)
    return out.reshape(cands.shape[0], -1)


def changed_symbols(q, members, cands, layout) -> tuple[np.ndarray, np.ndarray]:
    """The symbols that change when the codes of the values ``members`` take each row of ``cands``.

    ``q`` are the current codes in value order, ``members`` value indices and ``cands`` (C, len(members)). ``layout``
    is None (the symbols are the codes) or ``(shape, perm)`` (:meth:`Codec.residual_layout`). Returns the symbol
    positions (scan order) and the (C, positions) symbols there; every other symbol keeps its value.
    """
    q = np.asarray(q, dtype=np.int64).reshape(-1)
    members = np.asarray(members, dtype=np.int64)
    cands = np.asarray(cands, dtype=np.int64)
    if layout is None:
        return members, cands
    shape, perm = layout
    if perm is not None:
        inverse = np.empty(q.size, dtype=np.int64)
        inverse[perm] = np.arange(q.size)
        members, q = inverse[members], q[perm]
    where, terms = _affected(members, shape, np.full(q.size, -1, dtype=np.int64))
    return where, _new_symbols(q, cands, where, terms)


# the choice -------------------------------------------------------------------------------------------------------
def _model(symbols: np.ndarray) -> np.ndarray:
    """Bits of every symbol of magnitude up to the cap under the static histogram of the current symbols."""
    h = np.bincount(np.clip(symbols, -_CAP, _CAP) + _CAP, minlength=2 * _CAP + 1) + _SMOOTH_SYMBOL
    return -np.log2(h / h.sum())


def _price(table: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    """Bits of every row of ``symbols`` (C, m) under the model ``table``."""
    if not symbols.size or (symbols.min() >= -_CAP and symbols.max() <= _CAP):
        return table.take(symbols + _CAP).sum(axis=1)
    clipped = np.clip(symbols, -_CAP, _CAP)
    excess = np.abs(symbols - clipped)
    return table.take(clipped + _CAP).sum(axis=1) + np.log2(1.0 + excess).sum(axis=1) + np.count_nonzero(excess, axis=1)


def choose(
    r, w, labels, n_regions: int, step: float, k: int, tau_p: float | None = None, *, layout=None,
    choice: str = "rate", coded: Callable[[np.ndarray], int] | None = None,
) -> np.ndarray:
    """The offset index (int64, 0..K-1) of every region.

    With ``tau_p`` only offsets with ``|E_k(j)| <= tau_p`` are candidates; without it every offset is.
    ``choice="smallest-error"`` takes the smallest ``|E_k(j)|``, the lowest j on a tie. ``choice="rate"`` takes the
    candidate that codes cheapest: the bits of the symbols that change with the region's codes (its own and, under a
    ``layout`` of differences, those of its successors along every axis) under the static histogram of the field's
    current symbols, plus the bits of the index under the counts of the indices of the other regions (before a region
    is decided it counts evenly over its candidates). Regions are visited in label order; the histogram is rebuilt
    after every pass, at most four, and the passes are compared under one static table.

    Three assignments are then measured: every region on its candidate closest to the centre K // 2 of the grid (the
    lowest j on a tie), every region on its smallest error (only with ``tau_p``) and the best pass. ``coded(q)`` gives
    the bytes the base would write for the codes ``q`` (value order); without it they are measured as one static table,
    which is what a base with the plain residual coding writes. The bytes of the offsets stream are added, and the
    smallest is kept, a tie keeping the earlier of the three. So where the centre is a candidate everywhere, the choice
    never codes more than the base at the same bound plus a constant offsets stream, and it never codes more than
    ``"smallest-error"``; both hold for any base with a residual grid.

    Raises ValueError when a region has no candidate, naming it and the number of offsets that would give it one.
    """
    if choice not in CHOICES:
        raise ValueError(f"offset_choice must be one of {CHOICES}, got {choice!r}")
    r = np.asarray(r, dtype=np.float64).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    errors = None
    if tau_p is not None or choice == "smallest-error":
        errors = np.abs(region_errors(r, w, labels, n_regions, step, k))
    if tau_p is None:
        ok = np.ones((n_regions, k), dtype=bool)
    else:
        ok = errors <= tau_p
        none = np.flatnonzero(~ok.any(axis=1))
        if none.size:
            wk = np.bincount(labels, weights=w, minlength=n_regions)
            short = none[[k < offset_count(step / 2, float(wk[i]), tau_p) for i in none]]
            if short.size:
                need = offset_count(step / 2, float(wk.max()), tau_p)
                raise ValueError(
                    f"region {int(short[0])} has no offset among {k} that holds its integral; "
                    f"the count that always does is {need}"
                )
            # enough offsets, so only rounding in the errors can leave a region out: the closest offset is taken and
            # the verification of the encoder judges it
            ok[none, np.argmin(errors[none], axis=1)] = True
    if k == 1:
        return np.zeros(n_regions, dtype=np.int64)
    if choice == "smallest-error":
        return np.argmin(np.where(ok, errors, np.inf), axis=1).astype(np.int64)
    least = None if tau_p is None else np.argmin(np.where(ok, errors, np.inf), axis=1).astype(np.int64)
    return _cheapest(r, labels, n_regions, step, k, ok, layout, least, coded)


def _cheapest(r, labels, n_regions, step, k, ok, layout, least, coded) -> np.ndarray:
    values, value_labels = r, labels  # in value order, as ``coded`` takes the codes
    shape = perm = None
    if layout is not None:
        shape, perm = layout
        if perm is not None:
            r, labels = r[perm], labels[perm]
    table = offset_table(step, k)
    order = np.argsort(labels, kind="stable")
    ends = np.cumsum(np.bincount(labels, minlength=n_regions))
    members = np.split(order, ends[:-1])
    codes = np.rint(r / step).astype(np.int64)  # until a region is decided its codes are those of offset 0
    local = np.full(r.size, -1, dtype=np.int64)
    shares = ok / np.maximum(ok.sum(axis=1), 1)[:, None]
    counts = shares.sum(axis=0)
    j = np.full(n_regions, -1, dtype=np.int64)

    def static(codes):
        return len(encode_ints(codes if shape is None else _symbols(codes, shape)))

    def payload(chosen, codes):
        return static(codes) + len(offsets_stream(chosen, k).data)

    best = previous = None
    for _ in range(_MAX_PASSES):
        bits = _model(codes if shape is None else _symbols(codes, shape))
        changed = False
        for region, mem in enumerate(members):
            if mem.size == 0:
                continue
            cand = np.flatnonzero(ok[region])
            if j[region] < 0:
                counts -= shares[region]
            else:
                counts[j[region]] -= 1
            qc = np.rint((r[mem][None, :] - table[cand][:, None]) / step).astype(np.int64)
            if shape is None:
                sym = qc
            elif (box := _box(mem, shape)) is not None:
                sym = _box_symbols(codes, qc, box)
            else:
                where, terms = _affected(mem, shape, local)
                sym = _new_symbols(codes, qc, where, terms)
            index_bits = -np.log2(
                (np.maximum(counts[cand], 0.0) + _SMOOTH_INDEX) / (counts.sum() + _SMOOTH_INDEX * k)
            )
            m = int(np.argmin(_price(bits, sym) + index_bits))
            changed |= bool(cand[m] != j[region])
            j[region] = cand[m]
            codes[mem] = qc[m]
            counts[cand[m]] += 1
        chosen = np.maximum(j, 0)
        size = payload(chosen, codes)
        if best is None or size < best[0]:
            best = (size, chosen.copy())
        if not changed or (previous is not None and previous - size < _MIN_GAIN * previous):
            break
        previous = size

    def measured(chosen):
        q = np.rint((values - table[chosen][value_labels]) / step).astype(np.int64)
        rest = len(offsets_stream(chosen, k).data)
        return rest + (coded(q) if coded is not None else static(q if perm is None else q[perm]))

    centre = np.where(ok, np.abs(np.arange(k) - k // 2), k).argmin(axis=1).astype(np.int64)
    kept = [centre, best[1]] if least is None else [centre, least, best[1]]
    return min(kept, key=measured)  # the first on a tie


# the stream -------------------------------------------------------------------------------------------------------
def pack_offsets(j, k: int) -> bytes:
    """The indices at ``ceil(log2 k)`` bits each, most significant bit first, padded with zeros to a byte."""
    j = np.asarray(j, dtype=np.int64).reshape(-1)
    width = (k - 1).bit_length()
    bits = (j[:, None] >> np.arange(width - 1, -1, -1)) & 1
    return np.packbits(bits.astype(np.uint8).reshape(-1)).tobytes()


def unpack_offsets(data: bytes, n_regions: int, k: int) -> np.ndarray:
    """The indices of :func:`pack_offsets`; DescriptionError on a wrong length, nonzero padding or an index >= k."""
    width = (k - 1).bit_length()
    total = n_regions * width
    if len(data) != (total + 7) // 8:
        raise DescriptionError(f"the offsets stream holds {len(data)} bytes, expected {(total + 7) // 8}")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).astype(np.int64)
    if bits[total:].any():
        raise DescriptionError("the offsets stream has nonzero padding bits")
    j = bits[:total].reshape(n_regions, width) @ (1 << np.arange(width - 1, -1, -1, dtype=np.int64))
    if j.size and j.max() >= k:
        raise DescriptionError(f"an offsets index lies outside 0..{k - 1}")
    return j.astype(np.int64)


def offsets_stream(j, k: int) -> StreamSpec:
    """The ``offsets`` stream: the smaller of the entropy coded indices (``ans-static``) and the packed ones
    (``raw``); the entropy coded one on a tie."""
    j = np.asarray(j, dtype=np.int64).reshape(-1)
    coded, packed = encode_ints(j), pack_offsets(j, k)
    coder, data = ("ans-static", coded) if len(coded) <= len(packed) else ("raw", packed)
    return StreamSpec("offsets", "side", coder, int(j.size), data)


def read_offsets(data: bytes, coder: str, n_regions: int, k: int) -> np.ndarray:
    """The indices of an ``offsets`` stream of either coder; DescriptionError for anything else."""
    if coder == "raw":
        return unpack_offsets(data, n_regions, k)
    if coder != "ans-static":
        raise DescriptionError(f"the offsets stream has the coder {coder!r}")
    try:
        j = decode_ints(data, n_regions)
    except ValueError as exc:
        raise DescriptionError(f"cannot read the offsets stream: {exc}") from exc
    if j.size and (j.min() < 0 or j.max() >= k):
        raise DescriptionError(f"an offsets index lies outside 0..{k - 1}")
    return j


__all__ = [
    "OFFSET_LIMIT", "changed_symbols", "choose", "offset_count", "offset_of",
    "offset_table", "offsets_stream", "pack_offsets", "read_offsets",
    "region_errors", "unpack_offsets",
]
