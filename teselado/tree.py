"""Morton codes, region trees over grids (binary, quad or octree) and kd-trees over meshes and point clouds."""
from __future__ import annotations

import numpy as np

from teselado.domain import Domain

_BITS = {1: 63, 2: 32, 3: 21}


def _spread(v: np.ndarray, ndim: int) -> np.ndarray:
    """Insert ndim-1 zero bits between the bits of v (uint64)."""
    v = v.astype(np.uint64)
    if ndim == 1:
        return v
    if ndim == 2:
        v = (v | (v << np.uint64(16))) & np.uint64(0x0000FFFF0000FFFF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x00FF00FF00FF00FF)
        v = (v | (v << np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        v = (v | (v << np.uint64(2))) & np.uint64(0x3333333333333333)
        v = (v | (v << np.uint64(1))) & np.uint64(0x5555555555555555)
        return v
    v = v & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
    return v


def _compact(v: np.ndarray, ndim: int) -> np.ndarray:
    v = v.astype(np.uint64)
    if ndim == 1:
        return v
    if ndim == 2:
        v = v & np.uint64(0x5555555555555555)
        v = (v | (v >> np.uint64(1))) & np.uint64(0x3333333333333333)
        v = (v | (v >> np.uint64(2))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        v = (v | (v >> np.uint64(4))) & np.uint64(0x00FF00FF00FF00FF)
        v = (v | (v >> np.uint64(8))) & np.uint64(0x0000FFFF0000FFFF)
        v = (v | (v >> np.uint64(16))) & np.uint64(0x00000000FFFFFFFF)
        return v
    v = v & np.uint64(0x1249249249249249)
    v = (v | (v >> np.uint64(2))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v >> np.uint64(4))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v >> np.uint64(8))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v >> np.uint64(16))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v >> np.uint64(32))) & np.uint64(0x1FFFFF)
    return v


def morton_encode(coords: np.ndarray) -> np.ndarray:
    """Morton keys (uint64) of integer coordinates of shape (n, d), d in 1..3 (up to 32 bits per axis in 2D, 21 in 3D).

    Axis 0 takes the lowest bit of each group.
    """
    c = np.asarray(coords)
    if c.ndim != 2 or c.shape[1] not in (1, 2, 3):
        raise ValueError(f"coords must have shape (n, d) with d in 1..3, got {c.shape}")
    nd = c.shape[1]
    if c.size and (c.min() < 0 or int(c.max()) >= (1 << _BITS[nd])):
        raise ValueError(f"coordinates must be in [0, 2**{_BITS[nd]}) for {nd}D Morton codes")
    c = c.astype(np.uint64)
    key = np.zeros(c.shape[0], dtype=np.uint64)
    for a in range(nd):
        key |= _spread(c[:, a], nd) << np.uint64(a)
    return key


def morton_decode(keys: np.ndarray, ndim: int) -> np.ndarray:
    """Inverse of :func:`morton_encode`; returns uint64 coordinates of shape (n, ndim)."""
    if ndim not in (1, 2, 3):
        raise ValueError("ndim must be 1, 2 or 3")
    k = np.asarray(keys).astype(np.uint64)
    out = np.empty((k.size, ndim), dtype=np.uint64)
    for a in range(ndim):
        out[:, a] = _compact(k >> np.uint64(a), ndim)
    return out


Leaf = tuple[int, int]  # (level, morton key at that level); level 0 is the root


class RegionTree:
    """A binary, quad or octree over the index space of a grid, padded to the next power of two.

    A leaf is ``(level, key)``: ``level`` is the depth below the root (cells have side ``2**(root_level - level)``) and
    ``key`` the Morton key of the cell among the cells of that level. Cells wholly in the padding do not exist.
    """

    def __init__(self, shape, root_level: int, leaves: list[Leaf]):
        self.shape = tuple(int(n) for n in shape)
        self.ndim = len(self.shape)
        if not 1 <= self.ndim <= 3:
            raise ValueError("a region tree has 1 to 3 dimensions")
        self.root_level = int(root_level)
        self._leaves = sorted(set(leaves), key=self._order_key)

    # construction -----------------------------------------------------------------------------------------------
    @staticmethod
    def _root_level_for(shape) -> int:
        return max(int(max(shape)) - 1, 0).bit_length()

    @classmethod
    def uniform(cls, shape, patch: int) -> "RegionTree":
        shape = tuple(int(n) for n in shape)
        patch = int(patch)
        if patch < 1 or patch & (patch - 1):
            raise ValueError(f"patch must be a power of two, got {patch}")
        root = cls._root_level_for(shape)
        size_log = min(patch.bit_length() - 1, root)
        level = root - size_log
        side = 1 << size_log
        counts = [-(-n // side) for n in shape]
        cells = np.indices(counts, dtype=np.uint64).reshape(len(shape), -1).T
        keys = morton_encode(cells)
        return cls(shape, root, [(level, int(k)) for k in keys])

    # queries ----------------------------------------------------------------------------------------------------
    def _order_key(self, leaf: Leaf) -> int:
        level, key = leaf
        return key << (self.ndim * (self.root_level - level))

    def leaves(self) -> list[Leaf]:
        """The leaves sorted by Morton key (the pre-order of the tree)."""
        return list(self._leaves)

    def _origin_side(self, leaf: Leaf):
        level, key = leaf
        side = 1 << (self.root_level - level)
        cell = morton_decode(np.array([key], dtype=np.uint64), self.ndim)[0]
        return [int(c) * side for c in cell], side

    def leaf_slices(self, leaf: Leaf) -> tuple[slice, ...]:
        """Index slices of the leaf, clipped to the real shape."""
        origin, side = self._origin_side(leaf)
        return tuple(slice(o, min(o + side, n)) for o, n in zip(origin, self.shape))

    def _exists(self, level: int, key: int) -> bool:
        origin, _ = self._origin_side((level, key))
        return all(o < n for o, n in zip(origin, self.shape))

    def split(self, leaf: Leaf) -> list[Leaf]:
        """Replace a leaf by its children that intersect the real shape; returns them."""
        leaf = (int(leaf[0]), int(leaf[1]))
        if leaf not in set(self._leaves):
            raise ValueError(f"{leaf} is not a leaf of the tree")
        if leaf[0] >= self.root_level:
            raise ValueError("a unit cell cannot be split")
        nchild = 1 << self.ndim
        kids = [(leaf[0] + 1, (leaf[1] << self.ndim) | c) for c in range(nchild)]
        kids = [k for k in kids if self._exists(*k)]
        self._leaves.remove(leaf)
        self._leaves = sorted(self._leaves + kids, key=self._order_key)
        return kids

    # serialisation ----------------------------------------------------------------------------------------------
    def serialize(self) -> bytes:
        """One byte with the root level, then the pre-order split flags (one bit each) packed with packbits."""
        leafset = set(self._leaves)
        flags: list[int] = []
        stack: list[Leaf] = [(0, 0)]
        nchild = 1 << self.ndim
        while stack:
            node = stack.pop()
            if node[0] >= self.root_level:
                continue  # unit cell: no flag
            is_leaf = node in leafset
            flags.append(0 if is_leaf else 1)
            if not is_leaf:
                kids = [(node[0] + 1, (node[1] << self.ndim) | c) for c in range(nchild)]
                stack.extend(reversed([k for k in kids if self._exists(*k)]))
        return bytes([self.root_level]) + np.packbits(np.array(flags, dtype=np.uint8)).tobytes()

    @classmethod
    def deserialize(cls, data: bytes, shape) -> "RegionTree":
        shape = tuple(int(n) for n in shape)
        if len(data) < 1:
            raise ValueError("region tree stream is empty")
        root = data[0]
        if root != cls._root_level_for(shape):
            raise ValueError(f"root level {root} does not match shape {shape}")
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8, offset=1))
        tree = cls.__new__(cls)
        tree.shape, tree.ndim, tree.root_level = shape, len(shape), root
        nchild = 1 << tree.ndim
        leaves: list[Leaf] = []
        stack: list[Leaf] = [(0, 0)]
        pos = 0
        while stack:
            node = stack.pop()
            if node[0] >= root:
                leaves.append(node)
                continue
            if pos >= bits.size:
                raise ValueError("region tree stream is truncated")
            flag = int(bits[pos])
            pos += 1
            if flag:
                kids = [(node[0] + 1, (node[1] << tree.ndim) | c) for c in range(nchild)]
                stack.extend(reversed([k for k in kids if tree._exists(*k)]))
            else:
                leaves.append(node)
        tree._leaves = sorted(leaves, key=tree._order_key)
        return tree


class KdTree:
    """A kd-tree over points with deterministic median splits on the widest axis.

    Each node holding more than ``leaf_size`` points splits at the median of the widest axis (stable ordering, ties
    broken by point index): the first half (rounded down) goes left. ``leaves()`` returns the index arrays in pre-order.
    """

    def __init__(self, points, leaf_size: int = 16, *, _flags=None):
        self.points = np.asarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[0] < 1:
            raise ValueError("points must have shape (N, d) with N >= 1")
        if leaf_size < 1:
            raise ValueError("leaf_size must be at least 1")
        self.leaf_size = int(leaf_size)
        self._flags: list[int] = []
        self._leaves: list[np.ndarray] = []
        self._build(_flags)

    def _build(self, flags_in) -> None:
        pts = self.points
        pos = 0
        stack = [np.arange(pts.shape[0], dtype=np.int64)]
        while stack:
            idx = stack.pop()
            if idx.size >= 2:
                if flags_in is None:
                    flag = int(idx.size > self.leaf_size)
                else:
                    if pos >= len(flags_in):
                        raise ValueError("kd-tree stream is truncated")
                    flag = int(flags_in[pos])
                    pos += 1
                self._flags.append(flag)
            else:
                flag = 0
            if not flag:
                self._leaves.append(idx)
                continue
            sub = pts[idx]
            axis = int(np.argmax(sub.max(axis=0) - sub.min(axis=0)))
            order = np.lexsort((idx, sub[:, axis]))
            idx = idx[order]
            h = idx.size // 2
            stack.append(idx[h:])
            stack.append(idx[:h])

    def leaves(self) -> list[np.ndarray]:
        return [lf.copy() for lf in self._leaves]

    def serialize(self) -> bytes:
        """The pre-order split flags (one bit per node of two or more points), packed with packbits."""
        return np.packbits(np.array(self._flags, dtype=np.uint8)).tobytes()

    @classmethod
    def deserialize(cls, data: bytes, points) -> "KdTree":
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        return cls(points, 1, _flags=bits)


def point_order(domain: Domain) -> np.ndarray:
    """Canonical locality order of the values: C order for grids and latlon, Morton order for meshes and clouds."""
    n = domain.n_values
    if domain.kind in ("grid", "latlon"):
        return np.arange(n, dtype=np.int64)
    p = domain.points()
    d = p.shape[1]
    bits = _BITS[d]
    lo = p.min(axis=0)
    ext = p.max(axis=0) - lo
    top = float((1 << bits) - 1)
    q = np.zeros(p.shape, dtype=np.uint64)
    for a in range(d):
        if ext[a] > 0:
            q[:, a] = np.minimum(np.floor((p[:, a] - lo[a]) / ext[a] * top), top).astype(np.uint64)
    return np.argsort(morton_encode(q), kind="stable").astype(np.int64)
