"""Bound-targeted tessellation: candidate trees, the cost model, optimal tree pruning and the tree flag stream.

This module is torch-free: it decides *which* tessellation of a 2D domain to code, from the coded bits of every
candidate patch, and leaves the network that produces those bits to :mod:`teselado.learned.tessellation`.

Candidate trees
    * ``quad`` (grids and latitude-longitude grids): the quadtree of :class:`teselado.tree.RegionTree` over the index
      space. A node of side ``s > p_max`` is always split, a node of side ``s <= p_min`` is always a leaf, the nodes in
      between (``p_min < s <= p_max``) are the *decision* nodes and carry one flag.
    * ``kd`` (meshes and point clouds): the deterministic median-split tree of :class:`teselado.tree.KdTree`. A node of
      more than ``l_max`` points is always split, a node of at most ``l_min`` points is always a leaf, the nodes in
      between are the decision nodes.

Pruning
    The distortion is held by the error-bounded residual, so the cost of a tessellation is the rate alone. With
    ``J_leaf(n)`` the coded bits of node ``n`` as one patch (best level) and ``J_split(n)`` the sum of the optimal
    costs of its children, ``J*(n) = [n is a decision node] + min(J_leaf(n), J_split(n))``, a tie keeping the leaf;
    the pass is bottom-up over the candidate tree and returns the tessellation of minimum total cost (:func:`prune`).

Cost model
    A static model per stream from symbol counts with add-one smoothing over the alphabet seen,
    ``cost(a) = -log2((c(a) + 1) / (sum c + |A|))``; a symbol outside the alphabet costs
    ``-log2(1 / (sum c + |A| + 1))``.
    :func:`optimize` iterates twice: the first model counts every candidate node at every level, the second the streams
    of the first pruning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from teselado.description import DescriptionError
from teselado.domain import Domain
from teselado.tree import RegionTree

N_BOUND = 256  # bound grid indices 0..255
DECISION, SPLIT, LEAF = 0, 1, 2  # the kind of a candidate node: flagged, always split, always a leaf
_INF = float("inf")


# bound grid ---------------------------------------------------------------------------------------------------------
def bound_value(j, eps: float) -> np.ndarray:
    """``B(j) = eps 2^(j / 8)`` in float64."""
    return float(eps) * np.exp2(np.asarray(j, dtype=np.float64) / 8.0)


def bound_index(err, eps: float) -> np.ndarray:
    """The smallest ``j`` in 0.. with ``B(j) >= err`` (int64; 0 for any ``err <= eps``).

    The index can exceed 255 for a very fine ``eps``; the caller refuses it.
    """
    e = np.asarray(err, dtype=np.float64)
    eps = float(eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        j = np.ceil(8.0 * np.log2(np.maximum(e, eps) / eps)).astype(np.int64)
    j = np.maximum(j, 0)
    for _ in range(4):  # repair the last ulp of the logarithm in both directions
        low = bound_value(j, eps) < e
        j = np.where(low, j + 1, j)
        high = (j > 0) & (bound_value(np.maximum(j - 1, 0), eps) >= e)
        j = np.where(high, j - 1, j)
    return j


# candidate trees ----------------------------------------------------------------------------------------------------
def _pow2(v: int, name: str) -> int:
    if isinstance(v, bool) or int(v) != v or v < 1 or int(v) & (int(v) - 1):
        raise ValueError(f"{name} must be a power of two, got {v!r}")
    return int(v)


def fixed_patch_sizes(lo: int, hi: int) -> list[int]:
    """The patch sizes of the fixed trees of a codec's range: ``lo``, ``2 lo``, ... while at most ``hi``, and ``hi``
    itself when the doubling skips it (a grid range is powers of two, so it never does there)."""
    lo, hi = int(lo), int(hi)
    if lo < 1 or hi < lo:
        raise ValueError(f"the patch range must satisfy 1 <= lo <= hi, got {lo}, {hi}")
    out = [lo]
    while out[-1] * 2 <= hi:
        out.append(out[-1] * 2)
    if out[-1] != hi:
        out.append(hi)
    return out


class CandidateTree:
    """The candidate tree of a domain: nodes in pre-order (a node's id is its pre-order index; children come after it).

    Attributes: ``parent`` (-1 for the root), ``children`` (tuple per node), ``kind`` (``DECISION``, ``SPLIT`` or
    ``LEAF``), ``depth``, ``key`` (the Morton key on a quadtree, the node id on a k-d tree), ``size`` (points).
    :meth:`indices` gives the flat value indices of a node (C order inside a quad cell).
    """

    def __init__(self, family: str, n_values: int) -> None:
        self.family = family
        self.n_values = int(n_values)
        self.parent: np.ndarray
        self.children: list[tuple[int, ...]]
        self.kind: np.ndarray
        self.depth: np.ndarray
        self.key: np.ndarray
        self.size: np.ndarray
        self._idx: dict[int, np.ndarray] = {}
        self._region: RegionTree | None = None
        self._shape: tuple[int, int] | None = None

    # construction -------------------------------------------------------------------------------------------------
    @classmethod
    def quad(cls, shape, p_max: int = 64, p_min: int = 8) -> "CandidateTree":
        shape = tuple(int(n) for n in shape)
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(f"a quad candidate tree needs a 2D shape, got {shape}")
        p_max, p_min = _pow2(p_max, "p_max"), _pow2(p_min, "p_min")
        if p_min > p_max:
            raise ValueError(f"p_min={p_min} exceeds p_max={p_max}")
        t = cls("quad", shape[0] * shape[1])
        t._shape = shape  # type: ignore[assignment]
        root = RegionTree._root_level_for(shape)
        t._region = RegionTree(shape, root, [])
        parent, children, kind, depth, key, size = [], [], [], [], [], []
        stack = [(0, 0, -1)]
        while stack:
            level, k, par = stack.pop()
            nid = len(parent)
            side = 1 << (root - level)
            origin, _ = t._region._origin_side((level, k))
            h = min(origin[0] + side, shape[0]) - origin[0]
            w = min(origin[1] + side, shape[1]) - origin[1]
            parent.append(par)
            children.append(())
            depth.append(level)
            key.append(k)
            size.append(h * w)
            if par >= 0:
                children[par] = children[par] + (nid,)
            if side <= p_min:
                kind.append(LEAF)
                continue
            kind.append(SPLIT if side > p_max else DECISION)
            kids = [(level + 1, (k << 2) | c) for c in range(4)]
            kids = [c for c in kids if t._region._exists(*c)]
            stack.extend((lv, kk, nid) for lv, kk in reversed(kids))
        t._finish(parent, children, kind, depth, key, size)
        return t

    @classmethod
    def kd(cls, points, l_max: int = 1024, l_min: int = 64) -> "CandidateTree":
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 1:
            raise ValueError("points must have shape (N, d) with N >= 1")
        l_max, l_min = int(l_max), int(l_min)
        if l_min < 1 or l_max < l_min:
            raise ValueError(f"need 1 <= l_min <= l_max, got l_min={l_min}, l_max={l_max}")
        t = cls("kd", pts.shape[0])
        parent, children, kind, depth, size = [], [], [], [], []
        stack = [(np.arange(pts.shape[0], dtype=np.int64), -1, 0)]
        while stack:
            idx, par, d = stack.pop()
            nid = len(parent)
            parent.append(par)
            children.append(())
            depth.append(d)
            size.append(int(idx.size))
            t._idx[nid] = idx
            if par >= 0:
                children[par] = children[par] + (nid,)
            if idx.size <= l_min:
                kind.append(LEAF)
                continue
            kind.append(SPLIT if idx.size > l_max else DECISION)
            sub = pts[idx]
            axis = int(np.argmax(sub.max(axis=0) - sub.min(axis=0)))
            order = np.lexsort((idx, sub[:, axis]))
            idx = idx[order]
            h = idx.size // 2
            stack.append((idx[h:], nid, d + 1))
            stack.append((idx[:h], nid, d + 1))
        t._finish(parent, children, kind, depth, list(range(len(parent))), size)
        return t

    @classmethod
    def for_domain(cls, domain: Domain, *, p_max: int = 64, p_min: int = 8, l_max: int = 1024, l_min: int = 64):
        """The quadtree of a grid or latitude-longitude grid, the k-d tree of a mesh or point cloud."""
        if domain.shape is not None:
            return cls.quad(domain.shape, p_max, p_min)
        return cls.kd(domain.points(), l_max, l_min)

    def _finish(self, parent, children, kind, depth, key, size) -> None:
        self.parent = np.asarray(parent, dtype=np.int64)
        self.children = [tuple(c) for c in children]
        self.kind = np.asarray(kind, dtype=np.int8)
        self.depth = np.asarray(depth, dtype=np.int64)
        self.key = np.asarray(key, dtype=np.int64)
        self.size = np.asarray(size, dtype=np.int64)

    # queries ------------------------------------------------------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return int(self.parent.size)

    @property
    def decision_nodes(self) -> np.ndarray:
        return np.flatnonzero(self.kind == DECISION)

    @property
    def candidates(self) -> np.ndarray:
        """The nodes that can be a leaf (decision nodes and forced leaves), in pre-order."""
        return np.flatnonzero(self.kind != SPLIT)

    def indices(self, node: int) -> np.ndarray:
        """Flat value indices of the node (int64)."""
        node = int(node)
        if self.family == "kd":
            return self._idx[node]
        assert self._region is not None and self._shape is not None
        origin, side = self._region._origin_side((int(self.depth[node]), int(self.key[node])))
        H, W = self._shape
        rows = np.arange(origin[0], min(origin[0] + side, H), dtype=np.int64)
        cols = np.arange(origin[1], min(origin[1] + side, W), dtype=np.int64)
        return (rows[:, None] * W + cols[None, :]).reshape(-1)

    def descriptor(self, node: int) -> tuple[int, ...]:
        """``(level, morton key)`` on a quadtree, ``(pre-order index,)`` on a k-d tree."""
        if self.family == "quad":
            return int(self.depth[node]), int(self.key[node])
        return (int(node),)


# tessellations and the tree stream ----------------------------------------------------------------------------------
def leaves_from_choices(tree: CandidateTree, split) -> np.ndarray:
    """The leaves (node ids, pre-order) of the tessellation that splits the decision nodes with ``split`` set."""
    split = np.asarray(split, dtype=bool)
    out: list[int] = []
    stack = [0]
    while stack:
        n = stack.pop()
        k = tree.kind[n]
        if k == SPLIT or (k == DECISION and split[n]):
            stack.extend(reversed(tree.children[n]))
        else:
            out.append(n)
    return np.asarray(out, dtype=np.int64)


def tree_flags(tree: CandidateTree, leaves) -> np.ndarray:
    """The pre-order split flags (uint8) of the decision nodes visited by the tessellation with these leaves."""
    leafset = {int(n) for n in leaves}
    flags: list[int] = []
    stack = [0]
    while stack:
        n = stack.pop()
        is_leaf = n in leafset
        if tree.kind[n] == DECISION:
            flags.append(0 if is_leaf else 1)
        if not is_leaf:
            if tree.kind[n] == LEAF:
                raise ValueError(f"node {n} cannot be split but is not a leaf of the tessellation")
            stack.extend(reversed(tree.children[n]))
    return np.asarray(flags, dtype=np.uint8)


def encode_tree(tree: CandidateTree, leaves) -> tuple[bytes, int]:
    """(packed flag bits, number of flags) of a tessellation: the ``tree`` stream."""
    flags = tree_flags(tree, leaves)
    return np.packbits(flags).tobytes(), int(flags.size)


def decode_tree(tree: CandidateTree, data: bytes, count: int | None = None) -> np.ndarray:
    """The leaves (node ids, pre-order) the flags in ``data`` code; DescriptionError for a bad stream.

    ``count`` is the number of flags when the caller knows it; without it the traversal decides and the stream must
    be exactly the flags it read, padded with zero bits to a byte.
    """
    bits = np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))
    if count is not None:
        count = int(count)
        if len(data) != -(-count // 8):
            raise DescriptionError(
                f"the tree stream holds {len(data)} bytes but {count} flags need {-(-count // 8)}"
            )
    avail = bits.size if count is None else count
    out: list[int] = []
    pos = 0
    stack = [0]
    while stack:
        n = stack.pop()
        k = tree.kind[n]
        if k == DECISION:
            if pos >= avail:
                raise DescriptionError(f"the tree stream ends early: node {n} needs a flag after {pos}")
            flag = int(bits[pos])
            pos += 1
        else:
            flag = 1 if k == SPLIT else 0
        if flag:
            stack.extend(reversed(tree.children[n]))
        else:
            out.append(n)
    if count is not None and pos != count:
        raise DescriptionError(f"the tree stream holds {count} flags but the tessellation used {pos}")
    if len(data) != -(-pos // 8) or bits[pos:].any():
        raise DescriptionError(f"the tree stream has bytes or set bits after its {pos} flags")
    return np.asarray(out, dtype=np.int64)


# the cost model -----------------------------------------------------------------------------------------------------
class StreamModel:
    """The static model of one stream: add-one smoothed symbol counts, costs in bits."""

    def __init__(self, symbols) -> None:
        s = np.asarray(symbols).reshape(-1).astype(np.int64)
        self.values, self.counts = np.unique(s, return_counts=True)
        self.n = int(s.size)
        self.alphabet = int(self.values.size)

    def cost(self, symbols) -> np.ndarray:
        """Bits of each symbol (float64, same shape)."""
        s = np.asarray(symbols).astype(np.int64)
        flat = s.reshape(-1)
        if self.alphabet == 0:
            return np.zeros(s.shape)
        pos = np.minimum(np.searchsorted(self.values, flat), self.alphabet - 1)
        hit = self.values[pos] == flat
        c = np.where(hit, self.counts[pos], 0).astype(np.float64)
        denom = self.n + self.alphabet + np.where(hit, 0, 1)
        return (-np.log2((c + 1.0) / denom)).reshape(s.shape)

    def total(self, symbols) -> float:
        return float(self.cost(symbols).sum())


@dataclass
class NodeData:
    """What the network side gives the optimiser for every candidate node (arrays over all ``tree.n_nodes`` nodes).

    ``i_m`` (mean index, also for the forced-split nodes: they are the parents), ``j_g`` (gain index), ``digits``
    (n_nodes, Q, D) the FSQ digits of each quantizer, ``jb`` (n_nodes, Q + 1) the bound index of the prefix r = 0..Q,
    ``ptr`` (n_nodes + 1) the segments of the concatenated values and ``codes`` (Q + 1, total) the residual codes of
    the values under the prediction of level l.
    """

    tree: CandidateTree
    i_m: np.ndarray
    j_g: np.ndarray
    digits: np.ndarray
    jb: np.ndarray
    ptr: np.ndarray
    codes: np.ndarray

    @property
    def n_levels(self) -> int:
        return int(self.codes.shape[0])  # Q + 1

    @property
    def q(self) -> int:
        return self.n_levels - 1


@dataclass
class Models:
    """The stream models of the cost: levels, means, gains, bounds, one digit model per quantizer and the residual."""

    levels: StreamModel
    means: StreamModel
    gains: StreamModel
    bounds: StreamModel
    digits: list[StreamModel]
    residual: StreamModel


def mean_steps(tree: CandidateTree, i_m: np.ndarray) -> np.ndarray:
    """The mean index of every node minus its parent's (the root's parent is 0)."""
    par = np.where(tree.parent >= 0, tree.parent, 0)
    return np.where(tree.parent >= 0, i_m - i_m[par], i_m)


def _allowed(q: int, adapt_levels: bool, fixed_levels: int | None) -> list[int]:
    if adapt_levels:
        return list(range(q + 1))
    lv = q if fixed_levels is None else int(fixed_levels)
    if not 0 <= lv <= q:
        raise ValueError(f"fixed_levels must be in 0..{q}, got {lv}")
    return [lv]


def models_all(data: NodeData, adapt_levels: bool = True, fixed_levels: int | None = None) -> Models:
    """Model 0: every candidate node counted at every allowed level."""
    cand = data.tree.candidates
    q = data.q
    lv = _allowed(q, adapt_levels, fixed_levels)
    steps = mean_steps(data.tree, data.i_m)
    levels, gains, bounds, resid = [], [], [], []
    for lev in lv:
        levels.append(np.full(cand.size, lev))
        gains.append(data.j_g[cand] if lev >= 1 else np.zeros(cand.size, dtype=np.int64))
        bounds.append(data.jb[cand, 1 : lev + 1].reshape(-1) if lev >= 1 else data.jb[cand, 0])
        resid.append(_node_codes(data, lev, cand))
    digits = [StreamModel(data.digits[cand, k].reshape(-1)) for k in range(q)]
    return Models(
        StreamModel(np.concatenate(levels)),
        StreamModel(steps[cand]),
        StreamModel(np.concatenate(gains)),
        StreamModel(np.concatenate(bounds)),
        digits,
        StreamModel(np.concatenate(resid)),
    )


def _node_codes(data: NodeData, level: int, nodes) -> np.ndarray:
    parts = [data.codes[level, data.ptr[n] : data.ptr[n + 1]] for n in nodes]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def models_leaves(data: NodeData, leaves, levels) -> Models:
    """Model k: the actual streams of a tessellation (leaves in pre-order, one level each)."""
    leaves = np.asarray(leaves, dtype=np.int64)
    levels = np.asarray(levels, dtype=np.int64)
    q = data.q
    means = np.diff(data.i_m[leaves], prepend=0)
    gains = np.where(levels >= 1, data.j_g[leaves], 0)
    bounds = [data.jb[n, 1 : lev + 1] if lev >= 1 else data.jb[n, 0:1] for n, lev in zip(leaves, levels)]
    digits = [
        data.digits[leaves[levels > k], k].reshape(-1) for k in range(q)
    ]
    resid = [data.codes[lev, data.ptr[n] : data.ptr[n + 1]] for n, lev in zip(leaves, levels)]
    return Models(
        StreamModel(levels),
        StreamModel(means),
        StreamModel(gains),
        StreamModel(np.concatenate(bounds) if bounds else np.zeros(0)),
        [StreamModel(d) for d in digits],
        StreamModel(np.concatenate(resid) if resid else np.zeros(0)),
    )


def leaf_cost_parts(data: NodeData, models: Models, level: int) -> dict[str, np.ndarray]:
    """The terms of ``J_leaf(n, level)`` per node, in bits, by stream: ``levels``, ``means`` (against the parent's mean
    index), ``gains``, ``bounds``, ``symbols`` (the digits of the first ``level`` quantizers) and ``residual``."""
    tree, q = data.tree, data.q
    n_nodes = tree.n_nodes
    cs = np.concatenate([[0.0], np.cumsum(models.residual.cost(data.codes[level]))])
    gain = models.gains.cost(data.j_g) if level >= 1 else np.full(n_nodes, models.gains.cost(np.zeros(1))[0])
    if level >= 1:
        bound = models.bounds.cost(data.jb[:, 1 : level + 1]).sum(axis=1)
    else:
        bound = models.bounds.cost(data.jb[:, 0])
    digits = np.zeros(n_nodes)
    for k in range(min(level, q)):
        digits += models.digits[k].cost(data.digits[:, k, :]).sum(axis=1)
    return {
        "levels": models.levels.cost(np.full(n_nodes, level)),
        "means": models.means.cost(mean_steps(tree, data.i_m)),
        "gains": gain,
        "bounds": bound,
        "symbols": digits,
        "residual": cs[data.ptr[1:]] - cs[data.ptr[:-1]],
    }


def leaf_costs(
    data: NodeData, models: Models, adapt_levels: bool = True, fixed_levels: int | None = None
) -> np.ndarray:
    """``J_leaf(n, l)`` in bits, shape (n_nodes, Q + 1): ``inf`` for a level that is not allowed and for the nodes that
    cannot be leaves."""
    tree, q = data.tree, data.q
    out = np.full((tree.n_nodes, q + 1), _INF)
    cand = tree.candidates
    for lev in _allowed(q, adapt_levels, fixed_levels):
        j = sum(leaf_cost_parts(data, models, lev).values())
        out[cand, lev] = j[cand]
    return out


def estimate_by_stream(data: NodeData, models: Models, leaves, levels) -> dict[str, float]:
    """The model's estimate of each stream of a tessellation: the sum of the terms of its leaves (``tree`` is the number
    of flags visited). Every stream is priced under one static table: a residual coded by differences is priced on the
    differenced codes the data holds, and one coded in entropy classes is not modelled here."""
    leaves = np.asarray(leaves, dtype=np.int64)
    levels = np.asarray(levels, dtype=np.int64)
    out = {k: 0.0 for k in ("levels", "means", "gains", "bounds", "symbols", "residual")}
    for lev in np.unique(levels):
        sel = leaves[levels == lev]
        for k, v in leaf_cost_parts(data, models, int(lev)).items():
            out[k] += float(v[sel].sum())
    return out


# pruning ------------------------------------------------------------------------------------------------------------
@dataclass
class Pruning:
    """The result of one bottom-up pass: the leaves, their levels and the per-node costs."""

    leaves: np.ndarray
    levels: np.ndarray
    total: float  # J*(root) in bits
    j_star: np.ndarray
    j_leaf: np.ndarray  # (n_nodes, L): J_leaf(n, l)
    j_split: np.ndarray
    split: np.ndarray  # bool per node: the node is split (forced or chosen)
    best_level: np.ndarray


def prune(tree: CandidateTree, leaf_cost) -> Pruning:
    """Optimal tree pruning: the tessellation of minimum total cost ``J*`` (bottom-up, a tie keeps the leaf).

    ``leaf_cost`` is ``J_leaf(n)`` per node, or ``J_leaf(n, l)`` of shape (n_nodes, L) whose minimum over ``l`` (the
    first on a tie) is the node's leaf cost.
    """
    jl = np.asarray(leaf_cost, dtype=np.float64)
    if jl.ndim == 1:
        jl = jl[:, None]
    if jl.shape[0] != tree.n_nodes:
        raise ValueError(f"leaf_cost has {jl.shape[0]} rows for a tree of {tree.n_nodes} nodes")
    best = np.argmin(jl, axis=1)
    jleaf = jl[np.arange(tree.n_nodes), best]
    jstar = np.empty(tree.n_nodes)
    jsplit = np.full(tree.n_nodes, _INF)
    split = np.zeros(tree.n_nodes, dtype=bool)
    for n in range(tree.n_nodes - 1, -1, -1):
        k = tree.kind[n]
        if k == LEAF:
            jstar[n] = jleaf[n]
            continue
        s = 0.0
        for c in tree.children[n]:
            s += jstar[c]
        jsplit[n] = s
        if k == SPLIT:
            jstar[n], split[n] = s, True
        else:
            split[n] = s < jleaf[n]  # a tie keeps the leaf
            jstar[n] = 1.0 + min(jleaf[n], s)
    leaves = leaves_from_choices(tree, split)
    return Pruning(leaves, best[leaves], float(jstar[0]), jstar, jl, jsplit, split, best)


@dataclass
class OptimizeResult:
    """The two-iteration driver's output: the final tessellation and one :class:`Pruning` per iteration."""

    leaves: np.ndarray
    levels: np.ndarray
    estimate_bits: float
    iterations: list[Pruning] = field(default_factory=list)
    models: list[Models] = field(default_factory=list)


def optimize(
    tree_or_data,
    *,
    adapt_levels: bool = True,
    fixed_levels: int | None = None,
    iterations: int = 2,
    node_data: Callable[[], NodeData] | None = None,
) -> OptimizeResult:
    """Choose the tessellation and the levels: prune with model 0, re-count the streams of the result, prune again.

    ``tree_or_data`` is a :class:`NodeData`, or a :class:`CandidateTree` together with a ``node_data`` callable that
    builds the data once (so a network is only run when the optimiser is). Returns the last pruning's tessellation.
    """
    if isinstance(tree_or_data, NodeData):
        data = tree_or_data
    else:
        if node_data is None:
            raise ValueError("pass a NodeData, or a CandidateTree with a node_data callable")
        data = node_data()
    if int(iterations) < 1:
        raise ValueError("iterations must be at least 1")
    models = models_all(data, adapt_levels, fixed_levels)
    result = OptimizeResult(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0.0)
    for _ in range(int(iterations)):
        j = leaf_costs(data, models, adapt_levels, fixed_levels)
        pr = prune(data.tree, j)
        result.iterations.append(pr)
        result.models.append(models)
        models = models_leaves(data, pr.leaves, pr.levels)
    last = result.iterations[-1]
    result.leaves, result.levels, result.estimate_bits = last.leaves, last.levels, last.total
    return result


# helpers for the description ----------------------------------------------------------------------------------------
def ideal_bits(symbols) -> np.ndarray:
    """``-log2(c(a) / N)`` of every symbol under its own stream's empirical table (what the static ANS model costs)."""
    s = np.asarray(symbols).reshape(-1).astype(np.int64)
    if s.size == 0:
        return np.zeros(0)
    values, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    return -np.log2(counts[inverse] / float(s.size))


def stream_table_bytes(data: bytes) -> int:
    """The bytes the symbol table of an :func:`teselado.entropy.encode_ints` stream takes (its overhead)."""
    from teselado.entropy import get_varint

    n, pos = get_varint(data, 0)
    for _ in range(n):  # the smallest symbol and the gaps, then a count per symbol
        _, pos = get_varint(data, pos)
    for _ in range(n):
        _, pos = get_varint(data, pos)
    return pos


__all__ = [
    "CandidateTree", "DECISION", "LEAF", "SPLIT", "Models", "N_BOUND", "NodeData", "OptimizeResult", "Pruning",
    "StreamModel", "bound_index", "bound_value", "decode_tree", "encode_tree", "estimate_by_stream", "ideal_bits",
    "leaf_cost_parts", "leaf_costs",
    "leaves_from_choices", "mean_steps", "models_all", "models_leaves", "optimize", "prune", "stream_table_bytes",
    "tree_flags",
]

