"""Coding the integers of a residual: by their differences and by entropy classes named on a pruned tree.

A residual is a flat int64 array of codes in value order plus its *scan layout* ``(shape, permutation or None)``
(:func:`scan_layout`): the codes, permuted, fill an array of that shape. Its symbols are either the codes or their first
differences along every axis (zero outside), and they are coded with one static table or with a few, one a *class*.

Payload forms (the layout is known to both sides, so neither form needs a parameter):

* **plain** (coder ``ans-static``): :func:`teselado.entropy.encode_ints` of the codec's natural symbols (the
  differences for ``lorenzo``, the codes in value order for the patch codecs). This is what every earlier release wrote.
* **classed** (coder ``ans-classes``): byte 0 is 0x00 (an ``ans-static`` payload of at least one symbol never starts
  so), byte 1 the format (bit 0: the symbols are differences), a varint C (1 to 64). For C = 1 one ``ans-static``
  payload of the symbols in scan order. For C > 1 the split flags of a tree over the array (binary in 1-D, quad in
  2-D, oct in 3-D), the class of every leaf and one ``ans-static`` payload a class (see ``docs/container.md``).

The encoder writes the shortest of the plain form, one table over the other symbols, and classes over the codes or over
the differences. It is deterministic: its search works in exact integer arithmetic on fixed-point bit costs.
"""
from __future__ import annotations

import numpy as np

from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints, get_varint, put_varint
from teselado.tree import point_order

MODES = ("plain", "adaptive")
CLASSES = (2, 4, 8)  # the numbers of classes the encoder tries
MAX_CLASSES = 64  # the most a payload may name
ROUNDS = 8  # re-estimations of the tables and the class frequencies
_STARTS = (1, 3)  # the levels (second and fourth) whose nodes are classed first
_CLIP = 40  # the search sees the symbols clipped to -40..40
_BINS = 2 * _CLIP + 1
_SMOOTH_SYMBOL = 0.02
_SMOOTH_CLASS = 0.5
_SCALE = 1 << 8  # fixed point of the bit costs: integers, so every sum of them is exact in floating point
# the node sides of the tree by the number of dimensions, finest first
_SIDES = {1: (16, 32, 64, 128, 256, 512, 1024), 2: (4, 8, 16, 32, 64), 3: (4, 8, 16, 32)}


# layout and symbols -------------------------------------------------------------------------------------------------
def scan_layout(domain: Domain) -> tuple[tuple[int, ...], np.ndarray | None]:
    """``(shape, permutation or None)``: the grid shape of a grid or latitude-longitude grid, and for a mesh or point
    cloud its values as one axis in ``point_order``."""
    if domain.kind in ("grid", "latlon"):
        return tuple(domain.shape), None
    return (domain.n_values,), point_order(domain)


def check_mode(mode) -> str:
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"residual_coding must be one of {MODES}, got {mode!r}")
    return mode


def pop_mode(params: dict, default: str = "plain") -> dict:
    """Pop and check ``residual_coding`` from a codec's parameters and return what the codec keeps of it: nothing when
    a codec whose default is plain is plain, so its parameters and headers are those of the releases before."""
    mode = check_mode(params.pop("residual_coding", default))
    return {} if mode == default == "plain" else {"residual_coding": mode}


# the codecs with a network (teselado.learned), named here so that reading a header needs no torch
LEARNED_IDS = frozenset({"ae-predictor", "fsq", "rfsq", "set-field", "tessellation", "vqvae"})
# the parameters a header leaves out at the value the releases before had, which wrote no key for it
_UNWRITTEN = {
    "residual_coding": "plain",
    "decoder_precision": "single",
    "side_order": "reversed",
    "value_order": "morton",
}


def header_params(params: dict) -> dict:
    """The parameters as a header records them: ``residual_coding`` only when it is not plain, ``decoder_precision``
    only when it is not single, ``side_order`` only when it is not reversed, ``value_order`` only when it is not
    morton, and the same in the ``base_params`` of a wrapper."""
    out = {k: v for k, v in params.items() if k not in _UNWRITTEN or v != _UNWRITTEN[k]}
    if isinstance(out.get("base_params"), dict):
        out["base_params"] = header_params(out["base_params"])
    return out


def read_params(codec_id: str, params: dict) -> dict:
    """The parameters of a header of ``codec_id`` as a codec takes them, the counterpart of :func:`header_params`: a
    learned codec's header without ``decoder_precision`` was written in single precision, one of ``sperr`` without
    ``side_order`` with the sides reversed, and the same holds for the ``base_params`` of a wrapper, whose codec is
    ``base``. Every reader of a header's parameters goes through here."""
    out = dict(params)
    if codec_id in LEARNED_IDS:
        out.setdefault("decoder_precision", "single")
    if codec_id == "sperr":
        out.setdefault("side_order", "reversed")
    if isinstance(out.get("base"), str) and isinstance(out.get("base_params"), dict):
        out["base_params"] = read_params(out["base"], out["base_params"])
    return out


def _scan(codes: np.ndarray, layout) -> np.ndarray:
    shape, perm = layout
    return (codes if perm is None else codes[perm]).reshape(shape)


def _diff(a: np.ndarray) -> np.ndarray:
    for axis in range(a.ndim):
        a = np.diff(a, axis=axis, prepend=0)  # int64 wraps, and the cumulative sum wraps it back
    return a


def _undo(symbols: np.ndarray, layout, differences: bool) -> np.ndarray:
    """The codes in value order from the symbols in scan order."""
    shape, perm = layout
    r = symbols.reshape(shape)
    if differences:
        for axis in range(r.ndim):
            r = np.cumsum(r, axis=axis, dtype=np.int64)
    q = r.reshape(-1)
    if perm is None:
        return q
    out = np.empty_like(q)
    out[perm] = q
    return out


def _plain_symbols(codes: np.ndarray, layout, differences: bool) -> np.ndarray:
    return _diff(_scan(codes, layout)).reshape(-1) if differences else codes


# the tree -----------------------------------------------------------------------------------------------------------
class _Tree:
    """The node grids of every level (finest first) over an array of ``shape``."""

    def __init__(self, shape) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.ndim = len(self.shape)
        self.sides = _SIDES[min(self.ndim, 3)]
        self.grids = [tuple(-(-n // s) for n in self.shape) for s in self.sides]
        self.sizes = [int(np.prod(g)) for g in self.grids]
        # parent[lv]: the flat index at level lv+1 of every node of level lv
        self.parent = []
        for lv in range(len(self.sides) - 1):
            idx = [np.arange(n) // 2 for n in self.grids[lv]]
            self.parent.append(np.ravel_multi_index(np.ix_(*idx), self.grids[lv + 1]).reshape(-1))

    def up(self, a: np.ndarray, level: int) -> np.ndarray:
        """The sum over the children of every node of level ``level + 1`` of the rows of ``a`` (nodes of ``level``)."""
        grid = self.grids[level]
        a = a.reshape(*grid, -1)
        if any(n % 2 for n in grid):
            a = np.pad(a, [(0, n % 2) for n in grid] + [(0, 0)])
        a = a.reshape([s for n in grid for s in ((n + 1) // 2, 2)] + [a.shape[-1]])
        return a.sum(axis=tuple(range(1, 2 * self.ndim, 2))).reshape(self.sizes[level + 1], -1)

    def value_labels(self, cells: np.ndarray) -> np.ndarray:
        """A label per finest cell spread to the values (flat, C order of the array)."""
        s = self.sides[0]
        return cells.reshape(self.grids[0])[np.ix_(*[np.arange(n) // s for n in self.shape])].reshape(-1)

    def cell_of_values(self) -> np.ndarray:
        return self.value_labels(np.arange(self.sizes[0]))


# the class search ---------------------------------------------------------------------------------------------------
class _Search:
    """The histograms of the clipped symbols in the finest cells, and the alternation of pruning and table
    re-estimation. The bits of a node under a class are the sum of those of its cells, so only the finest level needs
    the histograms; every number summed is a non-negative integer small enough to be exact in its floating type."""

    def __init__(self, tree: _Tree, symbols: np.ndarray) -> None:
        self.tree = tree
        cl = (np.clip(symbols, -_CLIP, _CLIP) + _CLIP).astype(np.int64)
        lab = tree.cell_of_values()
        h = np.bincount(lab * _BINS + cl, minlength=tree.sizes[0] * _BINS).reshape(tree.sizes[0], _BINS)
        used = np.flatnonzero(h.sum(axis=0))  # only the bins some symbol falls in
        self.kind = np.float32 if symbols.size < 1 << 24 else np.float64
        self.hist = h[:, used].astype(self.kind)
        # per level: the sum of the magnitudes and the number of symbols of every node
        stats = [np.stack([h[:, used] @ np.abs(used - _CLIP), h.sum(axis=1)], axis=1)]
        for level in range(len(tree.sides) - 1):
            stats.append(tree.up(stats[level], level))
        self.activity = [t[:, 0] / t[:, 1] for t in stats]

    def _start(self, c: int, start: int) -> np.ndarray:
        """The finest cells classed by the C-quantiles of the mean magnitude of the nodes of level ``start``."""
        act = self.activity[start]
        z = np.searchsorted(np.quantile(act, np.linspace(0, 1, c + 1)[1:-1]), act, side="right")
        for level in range(start - 1, -1, -1):
            z = z[self.tree.parent[level]]
        return z

    def run(self, c: int, start: int):
        """(class per finest cell, split flags per level, class per node per level, leaf masks) after the rounds."""
        tree, h0 = self.tree, self.hist
        n_levels = len(tree.sides)
        fine = self._start(c, start)
        prior = np.full(c, np.rint(np.log2(c) * _SCALE))
        for _ in range(ROUNDS):
            member = (fine[None, :] == np.arange(c)[:, None]).astype(self.kind)
            table = (member @ h0).astype(np.float64)  # (C, used bins): the counts of each class
            total = table.sum(axis=1) + _SMOOTH_SYMBOL * _BINS
            cost_bits = np.rint(-np.log2((table + _SMOOTH_SYMBOL) / total[:, None]) * _SCALE).T.astype(np.float32)
            bits = (h0.astype(np.float32, copy=False) @ cost_bits).astype(np.float64)  # (nodes, C), level by level
            cost = None
            who, split = [], []
            for level in range(n_levels):
                if level:
                    bits = tree.up(bits, level - 1)
                m = bits + prior
                best = m.argmin(axis=1)
                own = m[np.arange(best.size), best]
                if level == 0:
                    cost, sp = own, np.zeros(best.size, dtype=bool)
                else:
                    kids = tree.up(cost[:, None], level - 1)[:, 0]
                    sp = kids < own
                    cost = np.where(sp, kids, own) + _SCALE  # one bit for the flag of this node
                who.append(best)
                split.append(sp)
            leaf, lab = self._top_down(who, split)
            count = np.full(c, _SMOOTH_CLASS)
            for level in range(n_levels):
                count += np.bincount(who[level][leaf[level]], minlength=c)
            prior = np.rint(-np.log2(count / count.sum()) * _SCALE)
            done = np.array_equal(lab, fine)
            fine = lab
            if done:
                break
        return fine, split, who, leaf

    def _top_down(self, who, split):
        tree = self.tree
        n_levels = len(tree.sides)
        leaf: list = [None] * n_levels
        exists = np.ones(tree.sizes[-1], dtype=bool)
        lab = None
        for lv in range(n_levels - 1, -1, -1):
            leaf[lv] = exists & ~split[lv]
            lab = np.where(leaf[lv], who[lv], -1) if lab is None else np.where(leaf[lv], who[lv], lab[tree.parent[lv]])
            if lv:
                exists = (exists & split[lv])[tree.parent[lv - 1]]
        return leaf, lab


def _pack_block(out: bytearray, data: bytes) -> None:
    put_varint(out, len(data))
    out += data


def _classed(tree: _Tree, symbols: np.ndarray, differences: bool, result):
    """The classed payload of a search result, or None when its leaves use one class: (bytes, number of classes)."""
    fine, split, who, leaf = result
    n_levels = len(tree.sides)
    leaf_classes = np.concatenate([who[lv][leaf[lv]] for lv in range(n_levels - 1, -1, -1)])
    used, first = np.unique(leaf_classes, return_index=True)
    if used.size < 2:
        return None
    order = used[np.argsort(first)]
    remap = np.full(int(order.max()) + 1, -1, dtype=np.int64)
    remap[order] = np.arange(order.size)
    flags = []
    exists = np.ones(tree.sizes[-1], dtype=bool)
    for lv in range(n_levels - 1, 0, -1):
        flags.append(split[lv][exists].astype(np.int64))
        exists = (exists & split[lv])[tree.parent[lv - 1]]
    flags = np.concatenate(flags)
    packed = b"\x00" + np.packbits(flags.astype(np.uint8)).tobytes()
    coded = b"\x01" + encode_ints(flags)
    out = bytearray([0, 1 if differences else 0])
    put_varint(out, int(order.size))
    _pack_block(out, packed if len(packed) <= len(coded) else coded)
    _pack_block(out, encode_ints(remap[leaf_classes]))
    label = remap[tree.value_labels(fine)]
    for k in range(order.size):
        _pack_block(out, encode_ints(symbols[label == k]))
    return bytes(out), int(order.size)


def _one_table(symbols: np.ndarray, differences: bool) -> bytes:
    return bytes([0, 1 if differences else 0, 1]) + encode_ints(symbols)


def encode_codes(codes, layout, *, differences: bool, mode: str) -> tuple[str, bytes]:
    """``(coder, payload)`` of the codes (flat, value order). ``differences`` says whether the codec's plain form codes
    the differences (``lorenzo``) or the codes (the patch codecs); ``mode`` is ``"plain"`` or ``"adaptive"``."""
    check_mode(mode)
    q = np.asarray(codes, dtype=np.int64).reshape(-1)
    natural = _plain_symbols(q, layout, differences)
    plain = encode_ints(natural)
    if mode == "plain" or q.size == 0:
        return "ans-static", plain
    scanned = _scan(q, layout)
    kinds = {False: scanned.reshape(-1), True: _diff(scanned).reshape(-1)}
    tree = _Tree(scanned.shape)
    # (bytes, classes, start, order): ties go to the plain form, then to fewer classes, then to the lower start
    best_key, best = (len(plain), 0, 0, 0), ("ans-static", plain)
    other = not differences
    data = _one_table(kinds[other], other)
    if (len(data), 1, 0, 0) < best_key:
        best_key, best = (len(data), 1, 0, 0), ("ans-classes", data)
    for order, diff in enumerate((differences, other)):
        search = _Search(tree, kinds[diff])
        for start in sorted({min(s, len(tree.sides) - 1) for s in _STARTS}):
            for c in CLASSES:
                out = _classed(tree, kinds[diff], diff, search.run(c, start))
                if out is None:
                    continue
                key = (len(out[0]), out[1], start, order)
                if key < best_key:
                    best_key, best = key, ("ans-classes", out[0])
    return best


# decoding -----------------------------------------------------------------------------------------------------------
def _table_total(data: bytes, limit: int) -> int:
    """The number of symbols the table of an ``ans-static`` payload declares; ValueError for a table that is not one
    :func:`encode_ints` writes or that declares more than ``limit`` symbols."""
    n, pos = get_varint(data, 0)
    if n > limit or n > len(data):
        raise ValueError("a symbol table holds more symbols than the stream may")
    for _ in range(n):
        _, pos = get_varint(data, pos)
    total = 0
    for _ in range(n):
        c, pos = get_varint(data, pos)
        if c < 1:
            raise ValueError("a symbol table holds a symbol with no occurrence")
        total += c
    if total > limit:
        raise ValueError("a symbol table counts more symbols than the stream may")
    return total


def _block(data: bytes, count: int) -> np.ndarray:
    """:func:`decode_ints` behind a check of the table, so that a damaged payload cannot reach the entropy coder."""
    if _table_total(data, count) != count:
        raise ValueError("the symbol counts do not add up to the number of values")
    return decode_ints(data, count)


def _take(data: bytes, pos: int) -> tuple[bytes, int]:
    size, pos = get_varint(data, pos)
    if size > len(data) - pos:
        raise ValueError("a block of the residual is truncated")
    return data[pos : pos + size], pos + size


def _is_classed(data: bytes, count: int) -> bool:
    return count > 0 and data[:1] == b"\x00"


def _head(data: bytes) -> tuple[bool, int, int]:
    """(differences, C, position after the head) of a classed payload."""
    if len(data) < 3 or data[0] != 0:
        raise ValueError("not a classed residual payload")
    if data[1] not in (0, 1):
        raise ValueError(f"unknown residual format byte {data[1]}")
    c, pos = get_varint(data, 2)
    if not 1 <= c <= MAX_CLASSES:
        raise ValueError(f"a residual names between 1 and {MAX_CLASSES} classes, got {c}")
    return bool(data[1]), c, pos


def _read_tree(data: bytes, pos: int, tree: _Tree, c: int):
    """The split flags and leaf classes: (split masks by level, leaf masks, class per node, position)."""
    n_levels = len(tree.sides)
    most = sum(tree.sizes[1:])
    block, pos = _take(data, pos)
    if not block or block[0] not in (0, 1):
        raise ValueError("the split flags are missing or of an unknown form")
    body = block[1:]
    if block[0] == 0:
        if len(body) > (most + 7) // 8:
            raise ValueError("the split flags are longer than any tree of this array")
        flags = np.unpackbits(np.frombuffer(body, dtype=np.uint8))
    else:
        total = _table_total(body, most)
        flags = decode_ints(body, total)
        if flags.size and (flags.min() < 0 or flags.max() > 1):
            raise ValueError("a split flag is neither 0 nor 1")
    split = [np.zeros(n, dtype=bool) for n in tree.sizes]
    exists: list = [None] * n_levels
    exists[-1] = np.ones(tree.sizes[-1], dtype=bool)
    used = 0
    for lv in range(n_levels - 1, 0, -1):
        m = int(exists[lv].sum())
        if used + m > flags.size:
            raise ValueError("the tree of the residual does not end")
        split[lv][exists[lv]] = flags[used : used + m] != 0
        used += m
        exists[lv - 1] = (exists[lv] & split[lv])[tree.parent[lv - 1]]
    if block[0] == 0:
        if len(body) != (used + 7) // 8 or flags[used:].any():
            raise ValueError("the split flags have bytes or set bits after the tree")
    elif used != flags.size:
        raise ValueError("the split flags hold more flags than the tree")
    leaf = [exists[lv] & ~split[lv] for lv in range(n_levels)]
    n_leaves = int(sum(int(m.sum()) for m in leaf))
    block, pos = _take(data, pos)
    classes = _block(block, n_leaves)
    if classes.size and (classes.min() < 0 or classes.max() >= c):
        raise ValueError("a leaf names a class outside the payload's classes")
    who = [np.full(n, -1, dtype=np.int64) for n in tree.sizes]
    at = 0
    for lv in range(n_levels - 1, -1, -1):
        m = int(leaf[lv].sum())
        who[lv][leaf[lv]] = classes[at : at + m]
        at += m
    if np.unique(classes).size != c:
        raise ValueError("a class has no leaf")
    return split, leaf, who, pos


def _cell_classes(tree: _Tree, leaf, who) -> np.ndarray:
    lab = who[-1]
    for lv in range(len(tree.sides) - 2, -1, -1):
        lab = np.where(leaf[lv], who[lv], lab[tree.parent[lv]])
    return lab


def _parse(data: bytes, layout):
    """A classed payload without its symbols decoded: (differences, C, tree, leaf masks, classes, value labels,
    class payloads). The block lengths and the declared symbol counts are checked."""
    shape = layout[0]
    n = int(np.prod(shape))
    differences, c, pos = _head(data)
    if c == 1:
        rest = data[pos:]
        if _table_total(rest, n) != n:
            raise ValueError("the symbol counts do not add up to the number of values")
        return differences, c, None, None, None, None, [rest]
    tree = _Tree(shape)
    _, leaf, who, pos = _read_tree(data, pos, tree, c)
    label = tree.value_labels(_cell_classes(tree, leaf, who))
    sizes = np.bincount(label, minlength=c)
    blocks = []
    for k in range(c):
        block, pos = _take(data, pos)
        if _table_total(block, int(sizes[k])) != sizes[k]:
            raise ValueError("the symbol counts of a class do not add up to its values")
        blocks.append(block)
    if pos != len(data):
        raise ValueError("unexpected bytes after the last class of the residual")
    return differences, c, tree, leaf, who, label, blocks


def _scan_symbols(data: bytes, layout):
    """(differences, symbols in scan order, class per value or None, class payloads) of a classed payload."""
    n = int(np.prod(layout[0]))
    differences, c, _, _, _, label, blocks = _parse(data, layout)
    if c == 1:
        return differences, decode_ints(blocks[0], n), None
    symbols = np.empty(n, dtype=np.int64)
    for k, block in enumerate(blocks):
        at = label == k
        symbols[at] = decode_ints(block, int(at.sum()))
    return differences, symbols, label


def decode_codes(data: bytes, layout, *, differences: bool) -> np.ndarray:
    """The codes (int64, flat, value order) of either form; ValueError for a malformed payload. ``differences`` is that
    of the codec's plain form; a classed payload says its own."""
    data = bytes(data)
    n = int(np.prod(layout[0]))
    if _is_classed(data, n):
        diff, symbols, _ = _scan_symbols(data, layout)
        return _undo(symbols, layout, diff)
    symbols = _block(data, n)
    return _undo(symbols, layout, True) if differences else symbols


def value_bits(data: bytes, layout, *, differences: bool) -> np.ndarray:
    """The ideal bits of the symbol of every value (flat, value order) under the table that codes it: ``-log2`` of its
    share of its stream or class."""
    data = bytes(data)
    n = int(np.prod(layout[0]))
    label = None
    if _is_classed(data, n):
        diff, symbols, label = _scan_symbols(data, layout)
        perm = layout[1]
    else:
        symbols = _block(data, n)
        perm = layout[1] if differences else None  # plain codes are already in value order
    bits = np.zeros(n)
    for k in range(1 if label is None else int(label.max()) + 1):
        at = slice(None) if label is None else label == k
        _, inverse, counts = np.unique(symbols[at], return_inverse=True, return_counts=True)
        if counts.size:
            bits[at] = -np.log2(counts[inverse.reshape(-1)] / float(counts.sum()))
    if perm is None:
        return bits
    out = np.empty(n)
    out[perm] = bits
    return out


def class_map(data: bytes, layout) -> dict | None:
    """What a payload says about its classes, without decoding its symbols: None for the plain form; else
    ``differences``, ``n_classes`` and, for more than one class, ``leaves`` (int32, one row a leaf in the stream's
    order: the start of its cell box along each axis of the layout, its side, its class; a box at the end of an axis
    may reach past it). ValueError for a malformed payload."""
    data = bytes(data)
    if not _is_classed(data, int(np.prod(layout[0]))):
        return None
    differences, c, tree, leaf, who, _, _ = _parse(data, layout)
    if c == 1:
        return {"differences": differences, "n_classes": 1}
    rows = []
    for lv in range(len(tree.sides) - 1, -1, -1):
        at = np.flatnonzero(leaf[lv])
        side = tree.sides[lv]
        start = [i * side for i in np.unravel_index(at, tree.grids[lv])]
        rows.append(np.stack(start + [np.full(at.size, side), who[lv][at]], axis=1))
    return {"differences": differences, "n_classes": c, "leaves": np.concatenate(rows).astype(np.int32)}


__all__ = [
    "CLASSES", "MAX_CLASSES", "MODES", "check_mode", "class_map", "decode_codes", "encode_codes", "header_params",
    "LEARNED_IDS", "read_params",
    "pop_mode", "scan_layout", "value_bits",
]
