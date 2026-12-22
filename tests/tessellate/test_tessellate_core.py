"""The torch-free part of the bound-targeted tessellation: candidate trees, pruning, tree flags, bound grid, costs."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from teselado.description import DescriptionError
from teselado.entropy import empirical_entropy_bits, encode_ints
from teselado.tessellate import (
    DECISION,
    LEAF,
    SPLIT,
    CandidateTree,
    NodeData,
    StreamModel,
    bound_index,
    bound_value,
    decode_tree,
    encode_tree,
    leaf_costs,
    leaves_from_choices,
    models_all,
    models_leaves,
    optimize,
    prune,
)
from teselado.tree import KdTree


# exhaustive reference ------------------------------------------------------------------------------------------------
def all_tessellations(tree: CandidateTree, node: int, leaf_cost: np.ndarray):
    """Every tessellation of the subtree of ``node`` as (total bits, leaves), the flag of a decision node included."""
    k = tree.kind[node]
    out = []
    if k != SPLIT:
        out.append((float(leaf_cost[node]) + (1.0 if k == DECISION else 0.0), (node,)))
    if k != LEAF:
        subs = [all_tessellations(tree, c, leaf_cost) for c in tree.children[node]]
        for combo in itertools.product(*subs):
            cost = sum(c for c, _ in combo) + (1.0 if k == DECISION else 0.0)
            out.append((cost, tuple(n for _, lv in combo for n in lv)))
    return out


def best_coarsest(options):
    """The minimum-cost tessellation, the one with the fewest leaves among equals."""
    return min(options, key=lambda o: (o[0], len(o[1])))


def decision_roots(tree: CandidateTree) -> list[int]:
    """The decision nodes whose parent is a forced split (or that are the root): independent subproblems."""
    return [int(n) for n in tree.decision_nodes if tree.parent[n] < 0 or tree.kind[tree.parent[n]] == SPLIT]


def random_costs(tree: CandidateTree, seed: int, hi: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cost = rng.integers(0, hi + 1, size=tree.n_nodes).astype(np.float64)
    cost[tree.kind == SPLIT] = np.inf
    return cost


def test_pruning_equals_exhaustive_search_quadtree():
    tree = CandidateTree.quad((64, 64), p_max=64, p_min=8)
    assert len(tree.decision_nodes) == 1 + 4 + 16  # three decision levels: sides 64, 32 and 16
    for seed in range(4):
        cost = random_costs(tree, seed, hi=40 + 10 * seed)
        total, leaves = best_coarsest(all_tessellations(tree, 0, cost))
        pr = prune(tree, cost)
        assert pr.total == pytest.approx(total)
        assert tuple(int(n) for n in pr.leaves) == leaves


def test_pruning_equals_exhaustive_search_with_many_ties():
    tree = CandidateTree.quad((64, 64), p_max=64, p_min=8)
    for seed in range(4):
        cost = random_costs(tree, 100 + seed, hi=2)  # costs in 0..2: ties everywhere
        total, leaves = best_coarsest(all_tessellations(tree, 0, cost))
        pr = prune(tree, cost)
        assert pr.total == pytest.approx(total)
        assert tuple(int(n) for n in pr.leaves) == leaves


def test_pruning_equals_exhaustive_search_kdtree():
    pts = np.random.default_rng(7).random((4096, 2))
    tree = CandidateTree.kd(pts, l_max=1024, l_min=64)
    roots = decision_roots(tree)
    assert len(roots) == 4 and all(tree.size[r] == 1024 for r in roots)
    for seed in range(3):
        cost = random_costs(tree, 200 + seed, hi=30)
        pr = prune(tree, cost)
        want_total, want_leaves = 0.0, []
        for r in roots:  # the forced splits above add nothing: the subtrees are independent
            t, lv = best_coarsest(all_tessellations(tree, r, cost))
            want_total += t
            want_leaves.extend(lv)
        assert pr.total == pytest.approx(want_total)
        assert [int(n) for n in pr.leaves] == want_leaves


def test_uniform_costs_give_the_uniform_tessellation():
    tree = CandidateTree.quad((128, 128), p_max=64, p_min=8)
    per_value = {8: 2.0, 16: 1.0, 32: 2.0, 64: 3.0}  # bits per value of a patch of this side: best at 16
    side = np.sqrt(tree.size).astype(int)
    cost = np.array([tree.size[n] * per_value.get(int(side[n]), np.inf) for n in range(tree.n_nodes)])
    pr = prune(tree, cost)
    assert len(pr.leaves) == (128 // 16) ** 2
    assert {int(tree.size[n]) for n in pr.leaves} == {16 * 16}


def test_local_detail_refines_only_locally():
    tree = CandidateTree.quad((128, 128), p_max=64, p_min=8)
    in_front = np.zeros(tree.n_nodes, dtype=bool)
    for n in tree.candidates:
        rows, cols = np.divmod(tree.indices(n), 128)
        in_front[n] = bool(((rows < 20) & (cols < 20)).any())
    side = np.sqrt(tree.size).astype(float)
    # a patch that holds the front costs more bits per value the larger it is; elsewhere the field is flat
    cost = np.where(in_front, tree.size * side / 8.0, tree.size * 0.1)
    cost[tree.kind == SPLIT] = np.inf
    pr = prune(tree, cost)
    sides = {int(n): int(side[n]) for n in pr.leaves}
    assert all(sides[n] == 8 for n in sides if in_front[n])
    assert any(sides[n] == 64 for n in sides)  # flat regions stay coarse
    assert len(pr.leaves) < (128 // 8) ** 2 // 2


def test_candidate_trees_partition_the_values_and_match_the_tree_module():
    for shape in [(384, 128), (64, 32), (100, 37), (5, 5)]:
        tree = CandidateTree.quad(shape, 64, 8)
        n = shape[0] * shape[1]
        rng = np.random.default_rng(1)
        split = rng.random(tree.n_nodes) < 0.5
        leaves = leaves_from_choices(tree, split)
        idx = np.concatenate([tree.indices(k) for k in leaves])
        assert np.array_equal(np.sort(idx), np.arange(n))
        assert tree.n_values == n
    pts = np.random.default_rng(2).random((3000, 2))
    tree = CandidateTree.kd(pts, l_max=512, l_min=32)
    everything = leaves_from_choices(tree, np.ones(tree.n_nodes, dtype=bool))
    want = KdTree(pts, 32).leaves()
    assert len(everything) == len(want)
    assert all(np.array_equal(tree.indices(a), b) for a, b in zip(everything, want))


@pytest.mark.parametrize("shape", [(384, 128), (64, 32), (100, 37), (5, 5)])
def test_tree_flags_round_trip_quadtree(shape):
    for p_max, p_min in [(64, 8), (16, 4)]:
        tree = CandidateTree.quad(shape, p_max, p_min)
        for seed in range(5):
            split = np.random.default_rng(seed).random(tree.n_nodes) < 0.6
            leaves = leaves_from_choices(tree, split)
            data, count = encode_tree(tree, leaves)
            assert np.array_equal(decode_tree(tree, data, count), leaves)
            assert count == sum(1 for n in _visited(tree, leaves) if tree.kind[n] == DECISION)
            if count > 8:
                with pytest.raises(DescriptionError):
                    decode_tree(tree, data[:-1], count)  # a stream that ends early


def _visited(tree, leaves):
    leafset = set(int(n) for n in leaves)
    stack, out = [0], []
    while stack:
        n = stack.pop()
        out.append(n)
        if n not in leafset:
            stack.extend(reversed(tree.children[n]))
    return out


def test_tree_flags_round_trip_kdtree():
    pts = np.random.default_rng(3).random((5000, 2))
    tree = CandidateTree.kd(pts, l_max=512, l_min=32)
    for seed in range(5):
        split = np.random.default_rng(seed).random(tree.n_nodes) < 0.6
        leaves = leaves_from_choices(tree, split)
        data, count = encode_tree(tree, leaves)
        assert np.array_equal(decode_tree(tree, data, count), leaves)


def test_a_tree_stream_that_ends_early_or_carries_extra_flags_raises():
    tree = CandidateTree.quad((64, 64), 64, 8)
    with pytest.raises(DescriptionError, match="ends early"):
        decode_tree(tree, b"\x80", 1)  # the root splits, its first child needs a flag that is not there
    leaves = leaves_from_choices(tree, np.zeros(tree.n_nodes, dtype=bool))
    data, count = encode_tree(tree, leaves)
    assert (data, count) == (b"\x00", 1)
    with pytest.raises(DescriptionError):
        decode_tree(tree, b"\x00\x00", 9)  # nine flags where one is read
    with pytest.raises(DescriptionError, match="ends early"):
        decode_tree(tree, b"\x80", 1)  # the root splits and its children need flags


def test_the_flag_count_is_optional_and_the_stream_must_be_exact():
    tree = CandidateTree.quad((64, 64), 64, 8)
    split = np.random.default_rng(4).random(tree.n_nodes) < 0.5
    leaves = leaves_from_choices(tree, split)
    data, count = encode_tree(tree, leaves)
    assert np.array_equal(decode_tree(tree, data), leaves)
    with pytest.raises(DescriptionError):
        decode_tree(tree, data + b"\x00")  # a byte after the last flag
    with pytest.raises(DescriptionError, match="ends early"):
        decode_tree(tree, data[: max(len(data) - 1, 0)])
    bad = bytearray(data)
    bad[-1] |= 0x01 if count % 8 else 0x00
    if count % 8:
        with pytest.raises(DescriptionError):
            decode_tree(tree, bytes(bad))


def test_a_field_smaller_than_p_min_is_one_leaf_without_flags():
    tree = CandidateTree.quad((5, 5), 64, 8)
    assert tree.n_nodes == 1 and tree.kind[0] == LEAF
    data, count = encode_tree(tree, np.array([0]))
    assert (data, count) == (b"", 0)
    assert list(decode_tree(tree, b"", 0)) == [0]


def test_bound_grid_is_minimal_and_safe():
    rng = np.random.default_rng(5)
    for eps in (1e-3, 0.37, 12.5):
        err = np.concatenate([
            eps * np.exp2(rng.uniform(-3, 30, size=4000)),
            bound_value(np.arange(0, 256), eps),  # exactly on the grid
            np.nextafter(bound_value(np.arange(0, 255), eps), np.inf),  # an ulp above a grid point
            [0.0, eps, eps * 0.5],
        ])
        j = bound_index(err, eps)
        assert (j >= 0).all()
        assert (bound_value(j, eps) >= err).all(), "a bound below the error it must hold"
        over = j > 0
        assert (bound_value(j[over] - 1, eps) < err[over]).all(), "a bound that is not the smallest of the grid"
        assert (j[err <= eps] == 0).all()
    assert bound_index(np.array([1e-3 * 2 ** (255 / 8) * 1.01]), 1e-3)[0] > 255


# the cost model -------------------------------------------------------------------------------------------------------
def test_cost_model_matches_counts():
    s = np.array([0, 0, 0, 1, 1, 5, 5, 5, 5, 5])
    m = StreamModel(s)
    n, alphabet = 10, 3
    want = {0: -math.log2(4 / (n + alphabet)), 1: -math.log2(3 / (n + alphabet)), 5: -math.log2(6 / (n + alphabet))}
    for a, bits in want.items():
        assert m.cost(np.array([a]))[0] == pytest.approx(bits)
    assert m.cost(np.array([9]))[0] == pytest.approx(-math.log2(1 / (n + alphabet + 1)))  # outside the alphabet
    assert m.total(s) == pytest.approx(3 * want[0] + 2 * want[1] + 5 * want[5])
    rng = np.random.default_rng(0)
    big = rng.choice(12, size=20000, p=np.array([40, 20, 10, 8, 6, 5, 4, 3, 2, 1, 0.5, 0.5]) / 100.0)
    model_bits = StreamModel(big).total(big)
    assert model_bits == pytest.approx(8 * len(encode_ints(big)), rel=0.03)
    assert model_bits == pytest.approx(empirical_entropy_bits(big), rel=0.01)


def synthetic_data(tree: CandidateTree, q: int = 2, seed: int = 0, shrink: bool = True) -> NodeData:
    rng = np.random.default_rng(seed)
    n = tree.n_nodes
    sizes = np.where(tree.kind != SPLIT, tree.size, 0)
    ptr = np.concatenate([[0], np.cumsum(sizes)])
    total = int(ptr[-1])
    codes = np.empty((q + 1, total), dtype=np.int64)
    for lv in range(q + 1):
        scale = 8.0 / (4**lv) if shrink else 3.0
        codes[lv] = np.rint(rng.normal(0, scale, total)).astype(np.int64)
    return NodeData(
        tree,
        rng.integers(-5, 6, n),
        rng.integers(0, 40, n),
        rng.integers(0, 8, (n, q, 6)),
        np.sort(rng.integers(0, 60, (n, q + 1)), axis=1)[:, ::-1].copy(),
        ptr,
        codes,
    )


def test_leaf_costs_follow_the_stream_models_term_by_term():
    tree = CandidateTree.quad((16, 16), p_max=16, p_min=8)
    data = synthetic_data(tree, q=2)
    models = models_all(data)
    j = leaf_costs(data, models)
    n, lv = 3, 2
    steps = data.i_m[n] - data.i_m[tree.parent[n]]
    want = (
        models.levels.cost(np.array([lv]))[0]
        + models.means.cost(np.array([steps]))[0]
        + models.gains.cost(np.array([data.j_g[n]]))[0]
        + models.bounds.cost(data.jb[n, 1 : lv + 1]).sum()
        + sum(models.digits[k].cost(data.digits[n, k]).sum() for k in range(lv))
        + models.residual.cost(data.codes[lv, data.ptr[n] : data.ptr[n + 1]]).sum()
    )
    assert j[n, lv] == pytest.approx(want)
    l0 = (
        models.levels.cost(np.array([0]))[0]
        + models.means.cost(np.array([steps]))[0]
        + models.gains.cost(np.array([0]))[0]
        + models.bounds.cost(data.jb[n, 0:1])[0]
        + models.residual.cost(data.codes[0, data.ptr[n] : data.ptr[n + 1]]).sum()
    )
    assert j[n, 0] == pytest.approx(l0)
    assert np.isinf(j[tree.kind == SPLIT]).all() if (tree.kind == SPLIT).any() else True
    fixed = leaf_costs(data, models, adapt_levels=False, fixed_levels=1)
    assert np.isinf(fixed[tree.candidates][:, [0, 2]]).all() and np.isfinite(fixed[tree.candidates][:, 1]).all()


def test_models_of_a_tessellation_count_its_streams():
    tree = CandidateTree.quad((16, 16), p_max=16, p_min=8)
    data = synthetic_data(tree, q=2)
    leaves = np.array([int(n) for n in tree.children[0]])
    levels = np.array([0, 1, 2, 1])
    m = models_leaves(data, leaves, levels)
    assert m.levels.n == 4 and m.means.n == 4
    assert m.digits[0].n == 3 * 6 and m.digits[1].n == 1 * 6  # leaves with more than q levels
    assert m.bounds.n == 1 + 1 + 2 + 1
    assert m.residual.n == 16 * 16


def test_two_iterations_choose_cheaper_levels_and_a_cheaper_tree():
    tree = CandidateTree.quad((32, 32), p_max=32, p_min=8)
    data = synthetic_data(tree, q=3, seed=3)
    res = optimize(data, iterations=2)
    assert len(res.iterations) == 2 and len(res.models) == 2
    assert res.estimate_bits == res.iterations[-1].total
    assert all(np.isfinite(pr.total) for pr in res.iterations)
    one = optimize(data, iterations=1)
    assert len(one.iterations) == 1
    flat = optimize(data, adapt_levels=False, fixed_levels=2)
    assert set(int(x) for x in flat.levels) == {2}
    assert np.array_equal(res.leaves, leaves_from_choices(tree, res.iterations[-1].split))


def test_optimize_runs_the_network_side_only_when_asked():
    tree = CandidateTree.quad((16, 16), p_max=16, p_min=8)
    calls = []

    def make():
        calls.append(1)
        return synthetic_data(tree, q=2)

    optimize(tree, node_data=make)
    assert calls == [1]
    with pytest.raises(ValueError):
        optimize(tree)


def test_candidate_tree_rejects_bad_parameters():
    with pytest.raises(ValueError):
        CandidateTree.quad((64, 64), p_max=48, p_min=8)
    with pytest.raises(ValueError):
        CandidateTree.quad((64, 64), p_max=8, p_min=16)
    with pytest.raises(ValueError):
        CandidateTree.quad((8, 8, 8))
    with pytest.raises(ValueError):
        CandidateTree.kd(np.zeros((10, 2)), l_max=8, l_min=16)
