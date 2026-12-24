"""Bound-targeted tessellation with certified prefixes (codec ``tessellation``) and the full Tesela codec (``tesela``).

The representation is that of the set-field tokenizer: patches coded as a quantized latent, the patch mean coded
apart and an error-bounded residual. The method makes two choices per field from the *actual coded bits*: the
tessellation (candidate quadtree on grids, k-d tree on meshes and point clouds, pruned bottom-up by
:mod:`teselado.tessellate`) and the number ``l_k`` of residual quantizers each patch stores (0 to 4). It also stores,
per patch and prefix, a certified bound on the error of the prefix prediction, so a description truncated after the
quantizer ``q`` decodes a field whose every value is within a recorded bound of the source.

Per patch (a node of the candidate tree) the encoder normalises

    ``i_m = round(mean / (2 eps))``, ``m_hat = 2 eps i_m``, ``g = max |u - m_hat|``,
    ``j_g = 0`` for ``g <= eps`` else ``min(255, ceil(8 log2(g / eps)))``, ``g_hat = eps 2^(j_g / 8)`` (1 for
    ``j_g = 0``), ``y = (u - m_hat) / g_hat``

and the network :class:`ResidualSetField` codes ``y``: a set encoder (the one of the set-field tokenizer, plus the patch
scale ``s = (log2(n) - 6) / 6`` before its linear head) to ``z`` in R^6, a residual FSQ with 4 quantizers, and the FiLM
SIREN decoder conditioned on ``[z_hat_r ; s]``. The prefix prediction with ``r`` quantizers is
``p^(r) = m_hat + g_hat dec(z_hat_r, s)`` and ``p^(0) = m_hat``; the leaf's prediction is ``p^(l_k)``.

Streams, in this order: ``tree`` (pre-order split flags of the decision nodes), ``levels``, ``means`` (differences of
the mean index to the previous leaf), ``gains``, ``bounds`` (per leaf the bound indices ``j`` of its prefixes, so that
``B(j) = eps 2^(j / 8)`` is at least the largest error of the prefix plus ``delta_pre = 1e-6 R``), ``symbols.q0`` to
``symbols.q<Q-1>`` (six digits per leaf with ``l_k > q``), ``residual`` and ``escapes``.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from vector_quantize_pytorch import ResidualFSQ

from teselado import tessellate as T
from teselado.certify import CertifiedCodec
from teselado.codecs.base import register
from teselado.codecs.residual import check_patch_param, decode_residual, residual_codes
from teselado.description import Description, DescriptionError, StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.learned.base import DomainCache, LearnedCodec, distinct_domains
from teselado.learned.nets import FilmSiren, SetEncoder, deterministic_cpu
from teselado.quantize import dequantize, dual_quantize
from teselado.residual_coding import encode_codes, header_params, pop_mode, scan_layout, value_bits

FSQ_LEVELS = (8, 8, 8, 5, 5, 5)
ARCHITECTURE = "residual-set-field"
POINT_BUDGET = 1 << 17  # padded points per network pass (the encoder's final pass and the decoder use the same plan)
MAX_NODES = 512  # nodes per network pass
TRAIN_POINTS = 1024  # points per patch in a training batch
PREFIX_DELTA_REL = 1e-6  # delta_pre / R: covers another machine's rounding of the network decode
HEAD = ("tree", "levels", "means", "gains", "bounds")


# network --------------------------------------------------------------------------------------------------------------
class ResidualSetField(nn.Module):
    """Set encoder, residual FSQ and FiLM SIREN decoder, with the patch scale conditioning both ends."""

    def __init__(self, width: int = 128, siren_width: int = 64, n_quantizers: int = 4, levels=FSQ_LEVELS) -> None:
        super().__init__()
        self.levels = tuple(int(v) for v in levels)
        self.dim = len(self.levels)
        self.n_q = int(n_quantizers)
        self.encoder = SetEncoder(width, self.dim, scale_dim=1, seed=11)
        self.rfsq = ResidualFSQ(levels=list(self.levels), num_quantizers=self.n_q, dim=self.dim)
        self.decoder = FilmSiren(siren_width, cond_dim=self.dim + 1, seed=12)

    @property
    def codebook_size(self) -> int:
        return int(self.rfsq.codebook_size)

    def quantize(self, z):
        """(parts (Q, B, D), digits (B, Q, D)): the dequantized output of each quantizer, with straight-through
        gradients, and the digit of each FSQ dimension (the algorithm of ``ResidualFSQ.forward``, stage by stage)."""
        r = self.rfsq
        with torch.autocast(device_type="cuda", enabled=False):
            x = z.float()[None]
            clamp = r.soft_clamp_input_value
            x = (x / clamp).tanh() * clamp
            residual, parts, digits = x, [], []
            for layer, scale in zip(r.layers, r.scales):
                q, idx = layer(residual / scale)
                q = q * scale
                residual = residual - q.detach()
                parts.append(q[0])
                digits.append(layer.indices_to_level_indices(idx[0]))
        return torch.stack(parts), torch.stack(digits, dim=1).long()

    def parts_from_digits(self, digits):
        """The dequantized stage outputs (Q, B, D) of digits (B, Q, D), bit-identical to those of :meth:`quantize`."""
        lv = torch.tensor(self.levels, dtype=torch.float32, device=digits.device)
        codes = digits.to(torch.float32) * (2.0 / (lv - 1.0)) - 1.0
        n_q = digits.shape[1]
        return codes.permute(1, 0, 2) * self.rfsq.scales[:n_q, None, :].to(codes.device)

    def decode_r(self, zhat, s, coords):
        """The decoded values (B, L) for the summed latent ``zhat`` (B, D) and the scale ``s`` (B, 1)."""
        return self.decoder(torch.cat([zhat, s.to(zhat.dtype)], dim=-1), coords)

    def decode_all(self, parts, s, coords):
        """The prefix decodes (Q, B, L) for r = 1..Q: the first r stage outputs summed."""
        cum = parts.cumsum(0)
        return torch.stack([self.decode_r(cum[r], s, coords) for r in range(cum.shape[0])])

    def forward(self, coords, vals, mask, s):
        """(prefix decodes (Q, B, L), digits (B, Q, D)) of patches given as sets."""
        parts, digits = self.quantize(self.encoder(coords, vals, mask, s))
        return self.decode_all(parts, s, coords), digits


# patch geometry -------------------------------------------------------------------------------------------------------
def unit_coords(sub: np.ndarray) -> np.ndarray:
    """The coordinates of a patch mapped to [-1, 1]^2 of its bounding box (float32), as the set-field tokenizer does."""
    lo = sub.min(axis=0)
    ext = sub.max(axis=0) - lo
    return np.where(ext > 0, 2.0 * (sub - lo) / np.where(ext > 0, ext, 1.0) - 1.0, 0.0).astype(np.float32)


def patch_scale(n) -> np.ndarray:
    """``s = (log2(n) - 6) / 6`` for patches of n points (float32)."""
    return ((np.log2(np.asarray(n, dtype=np.float64)) - 6.0) / 6.0).astype(np.float32)


def chunk_plan(counts: np.ndarray) -> list[np.ndarray]:
    """Groups of positions for the network passes: ascending point counts, bounded padded size and node count. A pure
    function of the counts, so the encoder and the decoder batch the same leaves together."""
    order = np.argsort(counts, kind="stable")
    out: list[np.ndarray] = []
    cur: list[int] = []
    for pos in order:
        c = int(counts[pos])
        if cur and ((len(cur) + 1) * c > POINT_BUDGET or len(cur) >= MAX_NODES):
            out.append(np.asarray(cur, dtype=np.int64))
            cur = []
        cur.append(int(pos))
    if cur:
        out.append(np.asarray(cur, dtype=np.int64))
    return out


def _pad(coords_list, counts, positions):
    n_b, length = len(positions), int(counts[positions].max())
    c = np.zeros((n_b, length, 2), dtype=np.float32)
    m = np.zeros((n_b, length), dtype=bool)
    for b, pos in enumerate(positions):
        n = int(counts[pos])
        c[b, :n] = coords_list[pos]
        m[b, :n] = True
    return torch.from_numpy(c), torch.from_numpy(m)


def differenced(data: T.NodeData, layout) -> T.NodeData:
    """The node data with every code replaced by its first differences along the scan layout, taken among the codes of
    its depth: per depth and level the codes of that depth's nodes are put in their places (a cell whose branch ended
    above holds those of the deepest candidate node that has it), differenced and read back per node."""
    tree, (shape, perm) = data.tree, layout
    cand = tree.candidates
    places = []  # per depth, ascending: (value indices, positions in ``codes``)
    for depth in np.unique(tree.depth[cand]):
        nodes = cand[tree.depth[cand] == depth]
        at = np.concatenate([tree.indices(n) for n in nodes])
        src = np.concatenate([np.arange(data.ptr[n], data.ptr[n + 1]) for n in nodes])
        places.append((at, src))
    n_levels = data.codes.shape[0]
    full = np.zeros((n_levels, tree.n_values), dtype=np.int64)
    for at, src in reversed(places):  # where no shallower depth reaches, the shallowest candidate that holds the cell
        full[:, at] = data.codes[:, src]
    out = np.empty_like(data.codes)
    for at, src in places:
        full[:, at] = data.codes[:, src]
        d = (full if perm is None else full[:, perm]).reshape((n_levels, *shape))
        for axis in range(1, d.ndim):
            d = np.diff(d, axis=axis, prepend=0)
        d = d.reshape(n_levels, -1)
        if perm is not None:
            d, scanned = np.empty_like(d), d
            d[:, perm] = scanned
        out[:, src] = d[:, at]
    return replace(data, codes=out)


def _check_param_bool(params: dict[str, Any], key: str, default: bool) -> bool:
    v = params.pop(key, default)
    if not isinstance(v, bool):
        raise ValueError(f"parameter {key!r} must be a boolean, got {v!r}")
    return v


def _check_opt_int(params: dict[str, Any], key: str, low: int, high: int) -> int | None:
    v = params.pop(key, None)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not low <= int(v) <= high:
        raise ValueError(f"parameter {key!r} must be None or an integer in [{low}, {high}], got {v!r}")
    return int(v)


def _check_pow2(params: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    v = check_patch_param(params, key, default, low, high)
    if v & (v - 1):
        raise ValueError(f"parameter {key!r} must be a power of two, got {v}")
    return v


class _Leaves:
    """The leaves of a description in pre-order: node ids, point indices, geometry and the decoded side streams."""

    def __init__(self, tree, leaves, levels, i_m, j_g, jb, digits, n_sym) -> None:
        self.tree, self.leaves, self.levels = tree, leaves, levels
        self.i_m, self.j_g, self.jb, self.digits, self.n_sym = i_m, j_g, jb, digits, n_sym
        self.idx = [tree.indices(n) for n in leaves]
        self.counts = np.array([a.size for a in self.idx], dtype=np.int64)
        self.ptr = np.concatenate([[0], np.cumsum(self.counts)])
        self.cat = np.concatenate(self.idx)

    @property
    def n(self) -> int:
        return int(self.leaves.size)


@register
class TessellationCodec(LearnedCodec):
    """The ``tessellation`` codec of the module docstring.

    Parameters: ``width`` (128) and ``siren_width`` (64) of the network, ``n_quantizers`` (4), ``fsq_levels``
    (8, 8, 8, 5, 5, 5); the candidate trees ``p_max`` (64) and ``p_min`` (8) on grids and latitude-longitude grids,
    ``l_max`` (1024) and ``l_min`` (64) on meshes and point clouds; the ablation switches ``adapt_tree`` and
    ``adapt_levels`` (True) with ``fixed_patch`` and ``fixed_levels``; ``iterations`` (2) of the pruning; ``tree_guard``
    (True): with ``adapt_tree`` the encoder also codes the field with every fixed tree of the patch range and keeps the
    description with the fewest payload bits (see :meth:`encode`); ``residual_coding`` (``"adaptive"``): the residual is
    coded by differences and entropy classes where that is shorter (:mod:`teselado.residual_coding`) and every tree is
    priced both ways; ``"plain"`` is one static table over the codes.
    ``architecture`` and the ``state_sha256`` of a description are records. The switches are encode-time choices: they
    are not part of the state.
    """

    id = "tessellation"
    residual_grid = True
    KINDS = ("grid", "latlon", "mesh2d", "pointcloud")
    default_batch = 32
    multi_domain = True
    _VARIANT_DROP = ("prefix_delta",)
    _VARIANT_SAME_ARCH = False

    def __init__(self, **params: Any) -> None:
        self._perturb: Callable[[np.ndarray], np.ndarray] | None = None  # test hook: noise on the network output
        self._pending: dict[str, Any] | None = None
        self._last_record: dict[str, Any] | None = None
        self._cache: dict[Any, Any] | None = None  # node data and streams shared by the two pricings of one tree
        self._priced = "codes"  # what the node costs of the current trial are priced on
        self._wrapper_params: dict[str, Any] | None = None  # the params of a certified encode that wraps this base
        self._val_track: dict[str, Any] = {"rel": math.inf, "per": None}
        self._trees = DomainCache()  # candidate trees, points and training contexts: 64 domains at most each
        self._pts = DomainCache()
        self._tctx = DomainCache()
        super().__init__(**params)

    # parameters ---------------------------------------------------------------------------------------------------
    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        sha = cls._pop_state_sha(params)
        arch = params.pop("architecture", ARCHITECTURE)
        if arch != ARCHITECTURE:
            raise ValueError(f"architecture must be {ARCHITECTURE!r}, got {arch!r}")
        levels = params.pop("fsq_levels", list(FSQ_LEVELS))
        if (
            not isinstance(levels, (list, tuple)) or not 1 <= len(levels) <= 8
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 2 <= int(v) <= 16 for v in levels)
        ):
            raise ValueError(f"fsq_levels must be 1 to 8 integers in [2, 16], got {levels!r}")
        out: dict[str, Any] = {
            "architecture": ARCHITECTURE,
            "width": check_patch_param(params, "width", 128, 8, 512),
            "siren_width": check_patch_param(params, "siren_width", 64, 8, 256),
            "n_quantizers": check_patch_param(params, "n_quantizers", 4, 1, 8),
            "fsq_levels": [int(v) for v in levels],
            "p_max": _check_pow2(params, "p_max", 64, 2, 256),
            "p_min": _check_pow2(params, "p_min", 8, 2, 256),
            "l_max": check_patch_param(params, "l_max", 1024, 2, 65536),
            "l_min": check_patch_param(params, "l_min", 64, 1, 65536),
            "adapt_tree": _check_param_bool(params, "adapt_tree", True),
            "tree_guard": _check_param_bool(params, "tree_guard", True),
            "adapt_levels": _check_param_bool(params, "adapt_levels", True),
            "fixed_patch": _check_opt_int(params, "fixed_patch", 2, 65536),
            "fixed_levels": _check_opt_int(params, "fixed_levels", 0, 8),
            "iterations": check_patch_param(params, "iterations", 2, 1, 4),
            **pop_mode(params, "adaptive"),
        }
        delta = params.pop("prefix_delta", None)
        if params:
            raise ValueError(f"unknown tessellation parameters {sorted(params)}")
        if out["p_min"] > out["p_max"]:
            raise ValueError(f"p_min={out['p_min']} exceeds p_max={out['p_max']}")
        if out["l_min"] > out["l_max"]:
            raise ValueError(f"l_min={out['l_min']} exceeds l_max={out['l_max']}")
        if out["fixed_levels"] is not None and out["fixed_levels"] > out["n_quantizers"]:
            raise ValueError(f"fixed_levels={out['fixed_levels']} exceeds n_quantizers={out['n_quantizers']}")
        if not out["adapt_levels"] and out["fixed_levels"] is None:
            raise ValueError("adapt_levels=False needs fixed_levels, the number of quantizers every leaf stores")
        if delta is not None:
            if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not delta >= 0:
                raise ValueError(f"prefix_delta must be a non-negative number, got {delta!r}")
            out["prefix_delta"] = float(delta)
        if sha is not None:
            out["state_sha256"] = sha
        return out

    def arch_params(self) -> dict[str, Any]:
        keys = ("architecture", "width", "siren_width", "n_quantizers", "fsq_levels")
        return {k: self._params[k] for k in keys}

    def _build_module(self) -> ResidualSetField:
        p = self._params
        return ResidualSetField(p["width"], p["siren_width"], p["n_quantizers"], p["fsq_levels"])

    # geometry -----------------------------------------------------------------------------------------------------
    def _points(self, domain: Domain) -> np.ndarray:
        return self._pts.get(domain.sha256(), lambda: np.ascontiguousarray(domain.points()[:, :2]))

    @staticmethod
    def _tree_args(params: dict[str, Any], domain: Domain) -> tuple[int, int]:
        grid = domain.shape is not None
        hi, lo = (params["p_max"], params["p_min"]) if grid else (params["l_max"], params["l_min"])
        if not params["adapt_tree"]:
            fixed = params["fixed_patch"] if params["fixed_patch"] is not None else hi
            hi = lo = int(fixed)
        return hi, lo

    def _tree(self, domain: Domain, params: dict[str, Any]) -> T.CandidateTree:
        hi, lo = self._tree_args(params, domain)
        key = (domain.sha256(), hi, lo)
        if domain.shape is not None:
            return self._trees.get(key, lambda: T.CandidateTree.quad(domain.shape, hi, lo))
        return self._trees.get(key, lambda: T.CandidateTree.kd(domain.points(), hi, lo))

    # the encoder ---------------------------------------------------------------------------------------------------
    def _node_data(self, module, u, tree, pts, eps, delta) -> T.NodeData:
        """Run the network over every candidate node and gather what the cost model needs (the estimate pass)."""
        q, dim = module.n_q, module.dim
        cand = tree.candidates
        n_nodes = tree.n_nodes
        idxs = [tree.indices(n) for n in cand]
        counts = np.array([a.size for a in idxs], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)])
        cat = np.concatenate(idxs)
        u_cat = u[cat]
        means = np.zeros(n_nodes)
        means[cand] = np.add.reduceat(u_cat, starts[:-1]) / counts
        for n in np.flatnonzero(tree.kind == T.SPLIT):
            means[n] = u[tree.indices(n)].mean()
        i_m = dual_quantize(means, eps)
        m_hat = dequantize(i_m, eps)
        m_c = m_hat[cand]
        dev = u_cat - np.repeat(m_c, counts)
        g = np.maximum.reduceat(np.abs(dev), starts[:-1])
        j_c = np.minimum(T.bound_index(g, eps), T.N_BOUND - 1)
        g_hat = np.where(j_c == 0, 1.0, T.bound_value(j_c, eps))
        y_cat = dev / np.repeat(g_hat, counts)
        coords = [unit_coords(pts[a]) for a in idxs]
        s_all = patch_scale(counts)
        pred = np.empty((q + 1, u_cat.size))
        pred[0] = np.repeat(m_c, counts)
        digits = np.zeros((n_nodes, q, dim), dtype=np.int64)
        for pos in chunk_plan(counts):
            c, m = _pad(coords, counts, pos)
            vals = np.zeros(m.shape, dtype=np.float32)
            for b, p in enumerate(pos):
                vals[b, : counts[p]] = y_cat[starts[p] : starts[p + 1]]
            s = torch.from_numpy(s_all[pos][:, None])
            with deterministic_cpu():
                parts, dg = module.quantize(module.encoder(c, torch.from_numpy(vals), m, s))
                yr = module.decode_all(parts, s, c).double().numpy()
            digits[cand[pos]] = dg.numpy()
            for b, p in enumerate(pos):
                n = int(counts[p])
                pred[1:, starts[p] : starts[p] + n] = m_c[p] + g_hat[p] * yr[:, b, :n]
        codes = np.stack([residual_codes(u_cat, pred[lv], eps) for lv in range(q + 1)])
        jb = np.zeros((n_nodes, q + 1), dtype=np.int64)
        for r in range(q + 1):
            err = np.maximum.reduceat(np.abs(u_cat - pred[r]), starts[:-1])
            jb[cand, r] = np.minimum(T.bound_index(err + delta, eps), T.N_BOUND - 1)
        j_g = np.zeros(n_nodes, dtype=np.int64)
        j_g[cand] = j_c
        full_ptr = np.zeros(n_nodes + 1, dtype=np.int64)
        sizes = np.zeros(n_nodes, dtype=np.int64)
        sizes[cand] = counts
        full_ptr[1:] = np.cumsum(sizes)
        return T.NodeData(tree, i_m, j_g, digits, jb, full_ptr, codes)

    def _predict(self, module, pts, lv: "_Leaves", eps: float, r_max: int) -> np.ndarray:
        """The prefix predictions (r_max + 1, total) over the concatenated leaf values: row r is ``p^(min(r, l_k))``.

        Used by the encoder's final pass and by every decode, so both batch the same leaves together."""
        m_hat = dequantize(lv.i_m, eps)
        g_hat = np.where(lv.j_g == 0, 1.0, T.bound_value(lv.j_g, eps))
        pred = np.empty((r_max + 1, lv.cat.size))
        pred[0] = np.repeat(m_hat, lv.counts)
        coords = [unit_coords(pts[a]) for a in lv.idx] if r_max else []
        s_all = patch_scale(lv.counts)
        for r in range(1, r_max + 1):
            pred[r] = pred[r - 1]
            sub = np.flatnonzero(lv.levels >= r)
            if sub.size == 0:
                continue
            sub_counts = lv.counts[sub]
            for pos in chunk_plan(sub_counts):
                leaf = sub[pos]
                c, m = _pad([coords[i] for i in sub], sub_counts, pos)
                s = torch.from_numpy(s_all[leaf][:, None])
                with deterministic_cpu():
                    parts = module.parts_from_digits(torch.from_numpy(lv.digits[leaf, :r, :]))
                    y = module.decode_r(parts.cumsum(0)[r - 1], s, c).double().numpy()
                for b, i in enumerate(leaf):
                    n = int(lv.counts[i])
                    pred[r, lv.ptr[i] : lv.ptr[i] + n] = m_hat[i] + g_hat[i] * y[b, :n]
            if self._perturb is not None:
                pred[r] = np.asarray(self._perturb(pred[r].copy()), dtype=np.float64)
        return pred

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        module = self._need_module(domain)
        p = self._params
        tree = self._tree(domain, p)
        pts = self._points(domain)
        u = x.astype(np.float64).reshape(-1)
        span = float(u.max() - u.min())
        delta = PREFIX_DELTA_REL * span
        cache = self._cache if self._cache is not None else {}
        if "data" not in cache:
            cache["data"] = self._node_data(module, u, tree, pts, eps, delta)
        data = cache["data"]
        if self._priced == "differences":
            data = differenced(data, scan_layout(domain))
        res = T.optimize(
            data, adapt_levels=p["adapt_levels"], fixed_levels=p["fixed_levels"], iterations=p["iterations"]
        )
        leaves, levels = res.leaves, res.levels
        key = (leaves.tobytes(), levels.tobytes())
        if key not in cache:  # both pricings may choose one tessellation: its streams are built once
            cache[key] = self._streams(module, pts, u, data, tree, leaves, levels, eps, delta, domain)
        specs, prefixes = cache[key]
        self._pending = {"prefixes": [dict(e) for e in prefixes], "delta": delta,
                         "record": self._record(res, data, tree)}
        return list(specs)

    def _streams(self, module, pts, u, data, tree, leaves, levels, eps, delta, domain):
        """The streams and header prefixes of one tessellation."""
        flags, n_flags = T.encode_tree(tree, leaves)
        j_g = np.where(levels >= 1, data.j_g[leaves], 0)
        lv = _Leaves(tree, leaves, levels, data.i_m[leaves], j_g, None, data.digits[leaves], None)
        q_max = int(levels.max()) if levels.size else 0
        pred = self._predict(module, pts, lv, eps, q_max)
        # the certified bound index of every stored prefix, from the very prediction the decoder will rebuild
        starts = lv.ptr[:-1]
        bound_lists: list[np.ndarray] = []
        jb = np.zeros((lv.n, q_max + 1), dtype=np.int64)
        for r in range(q_max + 1):
            err = np.maximum.reduceat(np.abs(u[lv.cat] - pred[r]), starts)
            jb[:, r] = T.bound_index(err + delta, eps)
        if jb.size and int(jb.max()) >= T.N_BOUND:
            leaf, r = np.argwhere(jb >= T.N_BOUND)[0]
            raise RuntimeError(
                f"leaf {int(leaf)} (node {int(leaves[leaf])}): the prefix bound index {int(jb[leaf, r])} of {int(r)} "
                f"quantizers exceeds {T.N_BOUND - 1}: eps={eps:.3g} is too fine for the bound grid"
            )
        for k in range(lv.n):
            bound_lists.append(jb[k, 1 : levels[k] + 1] if levels[k] >= 1 else jb[k, 0:1])
        flat_pred = np.empty(u.size)
        for k in range(lv.n):
            flat_pred[lv.idx[k]] = pred[levels[k], lv.ptr[k] : lv.ptr[k + 1]]
        specs = [
            StreamSpec("tree", "tree", "raw", n_flags, flags),
            StreamSpec("levels", "side", "ans-static", lv.n, encode_ints(levels)),
            StreamSpec("means", "side", "ans-static", lv.n, encode_ints(np.diff(lv.i_m, prepend=0))),
            StreamSpec("gains", "side", "ans-static", lv.n, encode_ints(j_g)),
        ]
        bounds = np.concatenate(bound_lists) if bound_lists else np.zeros(0, dtype=np.int64)
        specs.append(StreamSpec("bounds", "side", "ans-static", int(bounds.size), encode_ints(bounds)))
        for k in range(q_max):
            sel = levels > k
            sym = lv.digits[sel, k, :].reshape(-1)
            specs.append(StreamSpec(f"symbols.q{k}", "symbols", "ans-static", int(sym.size), encode_ints(sym)))
        layout = scan_layout(domain)
        coder, residual = encode_codes(
            residual_codes(u, flat_pred, eps), layout, differences=False, mode=self.residual_mode
        )
        specs.append(StreamSpec("residual", "residual", coder, int(u.size), residual))
        return specs, self._prefixes(specs, levels, jb, eps, q_max)

    @staticmethod
    def _prefixes(specs, levels, jb, eps, q_max) -> list[dict[str, Any]]:
        """The header prefixes, coarse to fine: the streams up to ``symbols.q<q>`` and the largest bound over leaves."""
        sizes = [len(s.data) for s in specs]
        out = []
        if q_max == 0:
            raw = [float(T.bound_value(jb[:, 0], eps).max())] if levels.size else [0.0]
            n_streams = [len(HEAD)]
        else:
            raw, n_streams = [], []
            for qq in range(q_max):
                r_eff = np.minimum(qq + 1, levels)
                j = jb[np.arange(levels.size), r_eff]
                raw.append(float(T.bound_value(j, eps).max()))
                n_streams.append(len(HEAD) + qq + 1)
        worst = 0.0
        bounds = []
        for b in reversed(raw):  # a suffix maximum: a bound never increases with the level
            worst = max(worst, b)
            bounds.append(worst)
        bounds.reverse()
        for lvl, (n, b) in enumerate(zip(n_streams, bounds)):
            out.append({"level": lvl, "streams": n, "bits": 8 * sum(sizes[:n]), "bound": b})
        return out

    def _record(self, res: T.OptimizeResult, data: T.NodeData, tree: T.CandidateTree) -> dict[str, Any]:
        """What the pruning did. ``estimate_by_stream`` stays an estimate under one static table per stream: under
        ``adaptive`` the residual is coded in its cheapest form, which may be classes."""
        dec = tree.decision_nodes
        its = []
        for pr in res.iterations:
            its.append(
                {
                    "node": dec.copy(),
                    "descriptor": np.array([tree.descriptor(n) for n in dec], dtype=np.int64).reshape(
                        dec.size, 2 if tree.family == "quad" else 1
                    ),
                    "j_leaf": pr.j_leaf[dec].copy(),
                    "j_split": pr.j_split[dec].copy(),
                    "split": pr.split[dec].copy(),
                    "estimate_bits": float(pr.total),
                }
            )
        est = T.estimate_by_stream(data, res.models[-1], res.leaves, res.levels)
        est["tree"] = float(T.tree_flags(tree, res.leaves).size)
        return {
            "family": tree.family,
            "estimate_bits": float(res.estimate_bits),
            "estimate_by_stream": est,
            "iterations": its,
        }

    def _encode_one_tree(self, values, domain: Domain, eps: float, **kwargs: Any) -> Description:
        """The description of this codec's own tree choice (the pruned tree, or the fixed tree), without the guard."""
        self._pending = None
        desc = super().encode(values, domain, eps, **kwargs)
        pend, self._pending = self._pending, None
        assert pend is not None
        h = desc.header
        h["prefixes"] = pend["prefixes"]
        prm = h["codec"]["params"]
        drop = ("l_max", "l_min") if domain.shape is not None else ("p_max", "p_min")
        for k in drop:
            prm.pop(k, None)
        if not prm.get("tree_guard", True):
            prm.pop("tree_guard")  # a codec without the guard writes the header of the releases before it
        prm["prefix_delta"] = float(pend["delta"])
        desc.validate()
        rec = pend["record"]
        self._set_actual(rec, desc)
        self._last_record = rec
        return desc

    @staticmethod
    def _set_actual(rec: dict[str, Any], desc: Description) -> None:
        rec["actual_bits"] = int(8 * sum(len(d) for n, d in desc.streams if n != "escapes"))
        by: dict[str, int] = {}
        for n, d in desc.streams:
            key = "symbols" if n.startswith("symbols.") else n
            by[key] = by.get(key, 0) + 8 * len(d)
        rec["actual_by_stream"] = by

    def _encode_priced(self, values, domain: Domain, eps: float, **kwargs: Any) -> list[tuple]:
        """This codec's own tree choice, without the guard: ``(priced_on, description, record)`` for the node costs
        priced on the codes and, under ``adaptive``, on their differences. The network runs once for both."""
        adaptive = self.residual_mode == "adaptive"
        self._cache, out = {}, []
        try:
            for priced in ("codes", "differences") if adaptive else ("codes",):
                self._priced = priced
                desc = self._encode_one_tree(values, domain, eps, **kwargs)
                rec = self._last_record
                assert rec is not None
                if adaptive:
                    rec["priced_on"] = priced
                out.append((priced, desc, rec))
        finally:
            self._cache, self._priced = None, "codes"
        return out

    def _fixed_codec(self, patch: int) -> "TessellationCodec":
        """The codec of the same weights and parameters that codes with the one fixed tree of ``patch``."""
        fixed = self.variant(adapt_tree=False, fixed_patch=int(patch))
        assert isinstance(fixed, TessellationCodec)
        fixed._perturb = self._perturb
        fixed._trees, fixed._pts = self._trees, self._pts  # the candidate trees are keyed by domain and range
        return fixed

    def encode(self, values, domain: Domain, eps: float, **kwargs: Any) -> Description:
        """The description of the field within ``eps``.

        With ``adapt_tree`` and ``tree_guard`` (the defaults) the encoder codes the field with the pruned tree and with
        every fixed tree of the patch range (what ``variant(adapt_tree=False, fixed_patch=s)`` writes, for ``s`` from
        ``p_min`` to ``p_max`` on grids and from ``l_min`` to ``l_max`` on meshes and point clouds) and returns the
        description with the fewest payload bits: a tie keeps the pruned tree, then the smaller patch. The pruning
        minimizes an estimate of the coded bits, so a fixed tree can code fewer; the guard makes the description at most
        the size of every fixed tree of the range.

        Under ``residual_coding="adaptive"`` every one of these trees is optimized twice, its node costs priced on the
        residual codes and on their differences, and the fewest bits of all of them are kept; a tie keeps the pruned
        tree priced on codes, then the pruned one priced on differences, then the smaller patch. The description is
        never larger than the plain one of the same field."""
        p = self._params
        if not (p["adapt_tree"] and p["tree_guard"]):
            _, best, rec = min(self._encode_priced(values, domain, eps, **kwargs), key=lambda t: t[1].payload_bits)
            self._last_record = rec
            return best
        hi, lo = (p["p_max"], p["p_min"]) if domain.shape is not None else (p["l_max"], p["l_min"])
        trees = [("pruned", None)] + [("fixed", int(s)) for s in T.fixed_patch_sizes(lo, hi)]
        cands, pruned, best = [], {}, None
        for tree, patch in trees:
            codec = self if tree == "pruned" else self._fixed_codec(patch)
            for priced, desc, rec in codec._encode_priced(values, domain, eps, **kwargs):
                entry = {"tree": tree, "patch": patch, "payload_bits": int(desc.payload_bits)}
                if self.residual_mode == "adaptive":
                    entry["priced_on"] = priced
                cands.append(entry)
                if tree == "pruned":
                    pruned[priced] = rec
                if best is None or desc.payload_bits < best[0].payload_bits:
                    best = (desc, tree, patch, priced)
        desc, tree, patch, priced = best
        rec = pruned[priced]  # the pruned tree priced as the description kept
        if tree == "fixed" and self._wrapper_params is not None:
            # the certified wrapper records the base parameters its decoder rebuilds the base with
            wp = self._wrapper_params
            wp["base_params"] = {**wp["base_params"], "adapt_tree": False, "fixed_patch": patch}
        rec["guard"] = {"kept": tree, "patch": patch, "candidates": cands}
        if self.residual_mode == "adaptive":
            rec["priced_on"] = priced
        self._set_actual(rec, desc)
        self._last_record = rec
        return desc

    def encode_with_record(self, values, domain: Domain, eps: float, **kwargs: Any):
        """``(description, record)``: the record holds, per pruning iteration and decision node, its descriptor,
        ``J_leaf`` per level, ``J_split`` and the choice, and the estimated against the actual bits."""
        desc = self.encode(values, domain, eps, **kwargs)
        assert self._last_record is not None
        return desc, self._last_record

    # reading a description -------------------------------------------------------------------------------------------
    def _read(self, streams: dict[str, bytes], domain: Domain, params: dict[str, Any], n_sym: int | None) -> _Leaves:
        """Parse the tree, level, mean, gain and bound streams and the first ``n_sym`` symbol streams (all when None).

        ValueError names the first stream that is missing or corrupt."""
        for name in HEAD:
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
        tree = self._tree(domain, params)
        leaves = T.decode_tree(tree, streams["tree"])
        n = int(leaves.size)
        nq = params["n_quantizers"]
        levels = decode_ints(streams["levels"], n)
        if n and (int(levels.min()) < 0 or int(levels.max()) > nq):
            raise ValueError(f"a leaf stores a number of quantizers outside 0..{nq}")
        i_m = np.cumsum(decode_ints(streams["means"], n), dtype=np.int64)
        j_g = decode_ints(streams["gains"], n)
        if n and (int(j_g.min()) < 0 or int(j_g.max()) >= T.N_BOUND):
            raise ValueError("a gain index lies outside 0..255")
        n_b = int(np.maximum(levels, 1).sum())
        bounds = decode_ints(streams["bounds"], n_b)
        if n_b and (int(bounds.min()) < 0 or int(bounds.max()) >= T.N_BOUND):
            raise ValueError("a bound index lies outside 0..255")
        offs = np.concatenate([[0], np.cumsum(np.maximum(levels, 1))])
        q_max = int(levels.max()) if n else 0
        read = q_max if n_sym is None else min(q_max, n_sym)
        dim = len(params["fsq_levels"])
        digits = np.zeros((n, nq, dim), dtype=np.int64)
        for k in range(read):
            name = f"symbols.q{k}"
            if name not in streams:
                raise ValueError(f"the {name} stream is missing")
            sel = np.flatnonzero(levels > k)
            sym = decode_ints(streams[name], int(sel.size) * dim).reshape(sel.size, dim)
            if sel.size and (sym.min() < 0 or (sym >= np.asarray(params["fsq_levels"])).any()):
                raise ValueError(f"the {name} stream holds a digit outside its FSQ level")
            digits[sel, k, :] = sym
        lv = _Leaves(tree, leaves, levels, i_m, j_g, (bounds, offs), digits, read)
        return lv

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        pred = self._prediction(streams, domain, eps, params)
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return decode_residual(pred.reshape(want), streams, eps, scan_layout(domain)).astype(dtype)

    def _prediction(self, streams, domain: Domain, eps: float, params) -> np.ndarray:
        module = self._need_module(domain, params)
        lv = self._read(streams, domain, params, None)
        if "residual" not in streams:
            raise ValueError("the residual stream is missing")
        q_max = int(lv.levels.max()) if lv.n else 0
        pred = self._predict(module, self._points(domain), lv, eps, q_max)
        flat = np.empty(domain.n_values)
        for k in range(lv.n):
            flat[lv.idx[k]] = pred[lv.levels[k], lv.ptr[k] : lv.ptr[k + 1]]
        return flat

    def _prefix_entry(self, description: Description, domain: Domain, level: int):
        h = description.header
        if h["codec"]["id"] != self.id:
            raise DescriptionError(f"codec mismatch: description is {h['codec']['id']!r}, this codec is {self.id!r}")
        if h["domain"]["sha256"] != domain.sha256():
            raise DescriptionError("domain mismatch: the description was written on a different domain (hash differs)")
        entry = next((p for p in h["prefixes"] if p["level"] == level), None)
        if entry is None:
            raise DescriptionError(f"the description has no prefix level {level}")
        nq = int(entry["streams"])
        lead = description.streams[:nq]
        want = list(HEAD) + [f"symbols.q{k}" for k in range(nq - len(HEAD))]
        if len(lead) < nq or [n for n, _ in lead] != want:
            raise DescriptionError(f"prefix level {level} does not start with the streams {want}")
        try:
            params = type(self)._validate_params(dict(h["codec"]["params"]))
        except ValueError as exc:
            raise DescriptionError(f"invalid codec parameters in the description: {exc}") from exc
        return h, params, dict(lead), nq - len(HEAD)

    def _read_prefix(self, description: Description, domain: Domain, level: int):
        h, params, lead, r_cap = self._prefix_entry(description, domain, level)
        try:
            lv = self._read(lead, domain, params, r_cap)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the prefix streams: {exc}") from exc
        if lv.n and r_cap == 0 and int(lv.levels.max()) > 0:
            raise DescriptionError(f"prefix level {level} holds no quantizer stream but leaves store quantizers")
        return h, params, lv, r_cap

    def decode_prefix(self, description: Description, domain: Domain, level: int) -> np.ndarray:
        """The prediction (float64, field units, no residual) rebuilt from the leading streams of ``prefixes[level]``:
        every leaf at ``r = min(level + 1, l_k)`` quantizers. Only those streams are read."""
        h, params, lv, r_cap = self._read_prefix(description, domain, level)
        module = self._need_module(domain, params)
        eps = float(h["bound"]["eps"])
        eff = _Leaves(lv.tree, lv.leaves, np.minimum(lv.levels, r_cap), lv.i_m, lv.j_g, None, lv.digits, None)
        pred = self._predict(module, self._points(domain), eff, eps, r_cap)
        flat = np.empty(domain.n_values)
        for k in range(eff.n):
            flat[eff.idx[k]] = pred[eff.levels[k], eff.ptr[k] : eff.ptr[k + 1]]
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return flat.reshape(want)

    def _leaf_bounds(self, lv: _Leaves, r_cap: int, eps: float) -> np.ndarray:
        bounds, offs = lv.jb
        r_eff = np.minimum(lv.levels, r_cap)
        pos = offs[:-1] + np.where(r_eff >= 1, r_eff - 1, 0)
        return T.bound_value(bounds[pos], eps)

    def prefix_bounds(self, description: Description, domain: Domain, level: int) -> np.ndarray:
        """The certified bound of every value of the prefix decode (float64, field shape), from ``bounds``."""
        h, params, lv, r_cap = self._read_prefix(description, domain, level)
        per_leaf = self._leaf_bounds(lv, r_cap, float(h["bound"]["eps"]))
        out = np.empty(domain.n_values)
        for k in range(lv.n):
            out[lv.idx[k]] = per_leaf[k]
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return out.reshape(want)

    def inspect(self, description: Description, domain: Domain) -> dict[str, np.ndarray]:
        """Arrays for the views of a description: the leaves, the leaf of every value, per leaf its quantizers, mean,
        gain and bound per prefix, and the ideal bits of each stream under its final table (their sum per stream is
        within the table overhead of ``stream_bits``)."""
        h = description.header
        if h["codec"]["id"] != self.id:
            raise DescriptionError(f"codec mismatch: description is {h['codec']['id']!r}, this codec is {self.id!r}")
        if h["domain"]["sha256"] != domain.sha256():
            raise DescriptionError("domain mismatch: the description was written on a different domain (hash differs)")
        eps = float(h["bound"]["eps"])
        try:
            params = type(self)._validate_params(dict(h["codec"]["params"]))
            streams = dict(description.streams)
            lv = self._read(streams, domain, params, None)
            if "residual" not in streams:
                raise ValueError("the residual stream is missing")
            layout = scan_layout(domain)
            res_bits = value_bits(streams["residual"], layout, differences=False)
            classed = streams["residual"][:1] == b"\x00"
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot read the streams: {exc}") from exc
        tree, n = lv.tree, lv.n
        label = np.empty(domain.n_values, dtype=np.int32)
        for k in range(n):
            label[lv.idx[k]] = k
        m_hat = dequantize(lv.i_m, eps)
        g_hat = np.where(lv.j_g == 0, 1.0, T.bound_value(lv.j_g, eps))
        n_pre = len(h["prefixes"])
        bounds = np.stack([self._leaf_bounds(lv, q + 1 if lv.levels.max(initial=0) else 0, eps) for q in range(n_pre)],
                          axis=1) if n_pre else np.zeros((n, 0))
        out: dict[str, np.ndarray] = {
            "leaf_node": lv.leaves.copy(),
            "leaf_level": tree.depth[lv.leaves].copy(),
            "value_leaf": label,
            "levels": lv.levels.copy(),
            "m_hat": m_hat,
            "g_hat": g_hat,
            "bounds": bounds,
        }
        if tree.family == "quad":
            out["leaf_key"] = tree.key[lv.leaves].copy()
        ideal: dict[str, np.ndarray] = {}
        flags_at = np.searchsorted(lv.leaves, np.flatnonzero(self._visited_decisions(tree, lv.leaves)))
        ideal["tree"] = np.bincount(flags_at, minlength=n).astype(np.float64)
        ideal["levels"] = T.ideal_bits(lv.levels)
        ideal["means"] = T.ideal_bits(np.diff(lv.i_m, prepend=0))
        ideal["gains"] = T.ideal_bits(lv.j_g)
        bounds_all, offs = lv.jb
        per_b = T.ideal_bits(bounds_all)
        ideal["bounds"] = np.add.reduceat(per_b, offs[:-1]) if per_b.size else np.zeros(n)
        q_max = int(lv.levels.max()) if n else 0
        for k in range(q_max):
            sel = np.flatnonzero(lv.levels > k)
            per = T.ideal_bits(lv.digits[sel, k, :].reshape(-1)).reshape(sel.size, -1).sum(axis=1)
            full = np.zeros(n)
            full[sel] = per
            ideal[f"symbols.q{k}"] = full
        ideal["residual"] = np.bincount(label, weights=res_bits, minlength=n)
        names = [nm for nm, _ in description.streams if nm != "escapes"]
        out["stream_names"] = np.array(names)
        sizes = dict((nm, d) for nm, d in description.streams)
        out["stream_bits"] = np.array([8 * len(sizes[nm]) for nm in names], dtype=np.int64)
        table = {nm: 0 if nm == "tree" else 8 * T.stream_table_bytes(sizes[nm]) for nm in names if nm != "residual"}
        # a classed residual holds several tables, the tree and the leaf classes: all it has beyond its symbols' bits
        table["residual"] = (
            max(int(8 * len(sizes["residual"]) - res_bits.sum()), 0) if classed
            else 8 * T.stream_table_bytes(sizes["residual"])
        )
        out["table_bits"] = np.array([table[nm] for nm in names], dtype=np.int64)
        for nm in names:
            out[f"ideal_bits.{nm}"] = ideal[nm]
        return out

    @staticmethod
    def _visited_decisions(tree: T.CandidateTree, leaves: np.ndarray) -> np.ndarray:
        """Boolean per node: a decision node the tessellation visited (its flag is in the stream)."""
        visited = np.zeros(tree.n_nodes, dtype=bool)
        leafset = set(int(v) for v in leaves)
        stack = [0]
        while stack:
            nd = stack.pop()
            visited[nd] = tree.kind[nd] == T.DECISION
            if nd not in leafset:
                stack.extend(tree.children[nd])
        return visited

    # training -----------------------------------------------------------------------------------------------------
    def _train_ctx(self, domain: Domain) -> dict[str, Any]:
        """The candidate tree of the domain, its points and the candidates by depth (cached per domain)."""

        def build() -> dict[str, Any]:
            tree = self._tree(domain, {**self._params, "adapt_tree": True})
            by_depth: dict[int, np.ndarray] = {}
            cand = tree.candidates
            for d in np.unique(tree.depth[cand]):
                by_depth[int(d)] = cand[tree.depth[cand] == d]
            return {"tree": tree, "pts": self._points(domain), "depths": by_depth, "keys": sorted(by_depth)}

        return self._tctx.get(domain.sha256(), build)

    def _prepare(self, fields, domain, lo, hi, val_domains=None):
        """One domain: its context. One per field: the context of every distinct training and validation domain is
        built here, once, before the timed steps (``fit`` raised the caches to hold them all)."""
        self._val_track = {"rel": math.inf, "per": None}
        span = max(hi - lo, 1e-30)
        self._prebuild(domain, val_domains)
        if isinstance(domain, Domain):
            return {**self._train_ctx(domain), "span": span}
        return {"span": span}

    def _prebuild(self, domain, val_domains) -> None:
        for d in distinct_domains(domain, val_domains):
            self._train_ctx(d)

    def _train_batch(self, ctx, fields, domain, rng, batch, lo, hi):
        per_field = not isinstance(domain, Domain)
        if not per_field:
            tc = ctx
        rows = []
        for _ in range(batch):
            for attempt in range(20):
                if per_field:
                    k = int(rng.integers(len(fields)))
                    tc = self._train_ctx(domain[k])
                depths = tc["depths"]
                keys = tc["keys"]
                d = keys[int(rng.integers(len(keys)))]
                node = int(depths[d][int(rng.integers(depths[d].size))])
                if not per_field:
                    k = int(rng.integers(len(fields)))
                f = np.asarray(fields[k], dtype=np.float64).reshape(-1)
                idx = tc["tree"].indices(node)
                v = f[idx]
                if not np.isfinite(v).all():
                    raise ValueError("a training field has non-finite values")
                dev = v - v.mean()
                g = float(np.abs(dev).max())
                if g > 1e-9 * ctx["span"] or attempt == 19:
                    break
            sub = unit_coords(tc["pts"][idx])
            take = np.arange(idx.size)
            if idx.size > TRAIN_POINTS:
                take = np.sort(rng.choice(idx.size, TRAIN_POINTS, replace=False))
            jitter = 2.0 ** (-float(rng.uniform(0.0, 1.0 / 8.0)))  # g_hat is up to 2^(1/8) above g at inference
            y = dev[take] / g * jitter if g > 0 else np.zeros(take.size)
            rows.append((sub[take], y.astype(np.float32), float(patch_scale(idx.size))))
        length = max(r[0].shape[0] for r in rows)
        c = np.zeros((batch, length, 2), dtype=np.float32)
        yv = np.zeros((batch, length), dtype=np.float32)
        m = np.zeros((batch, length), dtype=bool)
        s = np.zeros((batch, 1), dtype=np.float32)
        for b, (cc, yy, ss) in enumerate(rows):
            c[b, : len(yy)], yv[b, : len(yy)], m[b, : len(yy)], s[b, 0] = cc, yy, True, ss
        return torch.from_numpy(c), torch.from_numpy(yv), torch.from_numpy(m), torch.from_numpy(s)

    def _train_loss(self, module, batch):
        coords, y, mask, s = batch
        pred, _ = module(coords, y, mask, s)
        m = mask.to(pred.dtype)[None]
        return ((((pred - y[None]) ** 2) * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2))).sum()

    def _validate(self, module, ctx, fields, domain, lo, hi, device):
        """Relative L2 of the prefix reconstructions over the whole fields, averaged over the depths of the tree."""
        q = module.n_q
        per = np.zeros(q)
        per_mean = 0.0  # the same with every node predicted by its own mean (the network's output replaced by zero)
        count = 0
        with torch.no_grad():
            for i, a in enumerate(fields):
                tc = self._train_ctx(domain if isinstance(domain, Domain) else domain[i])
                tree, pts = tc["tree"], tc["pts"]
                f = np.asarray(a, dtype=np.float64).reshape(-1)
                den = float(np.linalg.norm(f - f.mean())) or 1.0
                for nodes in tc["depths"].values():
                    idxs = [tree.indices(n) for n in nodes]
                    counts = np.array([i.size for i in idxs], dtype=np.int64)
                    coords = [unit_coords(pts[i]) for i in idxs]
                    s_all = patch_scale(counts)
                    sse = np.zeros(q)
                    sse_mean = 0.0
                    for pos in chunk_plan(counts):
                        c, m = _pad(coords, counts, pos)
                        vals = np.zeros(m.shape, dtype=np.float32)
                        mean = np.zeros(len(pos))
                        gain = np.zeros(len(pos))
                        for b, p in enumerate(pos):
                            v = f[idxs[p]]
                            mean[b] = v.mean()
                            gain[b] = float(np.abs(v - mean[b]).max())
                            if gain[b] > 0:
                                vals[b, : v.size] = (v - mean[b]) / gain[b]
                        s = torch.from_numpy(s_all[pos][:, None]).to(device)
                        y, _ = module(c.to(device), torch.from_numpy(vals).to(device), m.to(device), s)
                        y = y.double().cpu().numpy()
                        for b, p in enumerate(pos):
                            n = int(counts[p])
                            v = f[idxs[p]]
                            sse += (((mean[b] + gain[b] * y[:, b, :n]) - v[None]) ** 2).sum(axis=1)
                            sse_mean += float(((v - mean[b]) ** 2).sum())
                    per += np.sqrt(sse) / den
                    per_mean += math.sqrt(sse_mean) / den
                    count += 1
        per = per / max(count, 1)
        rel = float(per[-1])
        trk = self._val_track
        if trk["per"] is None or rel < trk["rel"]:
            trk["rel"], trk["per"] = rel, [float(v) for v in per]
        return {"rel_l2": rel, "rel_l2_mean": per_mean / max(count, 1)}

    def fit(self, samples, domain: Domain, **kwargs: Any):
        """Train on fields of ``domain`` (see :func:`teselado.learned.train.fit`); the record adds
        ``val_rel_l2_prefix``, the validation relative L2 of the prefix reconstructions with 1..4 quantizers."""
        rec = super().fit(samples, domain, **kwargs)
        rec["val_rel_l2_prefix"] = list(self._val_track["per"] or [])
        return rec


@register
class TeselaCodec(CertifiedCodec):
    """``tesela``: the certified conservative recovery with the ``tessellation`` codec as its base.

    The defaults are those of ``certified`` (regions ``blocks`` of 16, one functional, ``beta`` ``"auto"``, ``anchor``
    ``"auto"``). The base streams are ``base.<name>`` and the header carries the base's prefixes (the anchor stream,
    when there is one, counts first). The network state lives in the base: ``fit``, ``init_untrained``, ``load_state``,
    ``save_state`` and ``TeselaCodec.with_base(trained_tessellation, ...)`` reach it.
    """

    id = "tesela"
    trainable = True  # the base network needs a fitted state

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        base = params.get("base", "tessellation")
        if base != "tessellation":
            raise ValueError(f"the base of tesela is the tessellation codec, got {base!r}")
        return super()._validate_params({**params, "base": "tessellation"})

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        bp = {k: v for k, v in self._params["base_params"].items() if k != "state_sha256"}
        self._base_instance = TessellationCodec(**bp)

    @property
    def base(self) -> TessellationCodec:
        assert isinstance(self._base_instance, TessellationCodec)
        return self._base_instance

    def _sync(self) -> None:
        self._params["base_params"] = self.base.params

    def _encode_one(self, x, domain, eps, tau, params, *args: Any):
        """The certified encode of one trial. The base encoder may keep a fixed tree (the tree guard): the header then
        records the base parameters that tree needs, which the decoder rebuilds the base with."""
        base = self.base
        params["base_params"] = header_params(params["base_params"])  # a plain base writes the header of 0.1.3
        base._wrapper_params = params
        try:
            return super()._encode_one(x, domain, eps, tau, params, *args)
        finally:
            base._wrapper_params = None

    def fit(self, samples, domain: Domain, **kwargs: Any):
        rec = self.base.fit(samples, domain, **kwargs)
        self._sync()
        return rec

    def init_untrained(self, *args: Any, **kwargs: Any):
        self.base.init_untrained(*args, **kwargs)
        self._sync()
        return self

    def load_state(self, path) -> None:
        self.base.load_state(path)
        self._sync()

    def save_state(self, path) -> None:
        self.base.save_state(path)

    @property
    def state_sha256(self) -> str | None:
        return self.base.state_sha256

    @property
    def training_record(self):
        return self.base.training_record

    def prefix_bounds(self, description: Description, domain: Domain, level: int, *, labels=None) -> np.ndarray:
        """The certified bound of every value of the prefix decode (the base's, from its ``bounds`` stream)."""
        base, base_desc, _ = self._prefix_context(description, domain, labels)
        return base.prefix_bounds(base_desc, domain, level)

    def inspect(self, description: Description, domain: Domain, *, labels=None) -> dict[str, np.ndarray]:
        """:meth:`TessellationCodec.inspect` of the base description inside this one."""
        base, base_desc, _ = self._prefix_context(description, domain, labels)
        return base.inspect(base_desc, domain)


__all__ = ["ResidualSetField", "TeselaCodec", "TessellationCodec"]
