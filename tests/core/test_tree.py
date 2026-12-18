import numpy as np
import pytest

from teselado.domain import Domain
from teselado.tree import KdTree, RegionTree, morton_decode, morton_encode, point_order


@pytest.mark.parametrize("ndim,bits", [(2, 32), (3, 21)])
def test_morton_round_trip(ndim, bits):
    rng = np.random.default_rng(0)
    c = rng.integers(0, 2**bits, size=(5000, ndim), dtype=np.uint64)
    c[0] = 0
    c[1] = 2**bits - 1
    k = morton_encode(c)
    assert k.dtype == np.uint64
    assert np.array_equal(morton_decode(k, ndim), c)


def test_morton_known_values_and_limits():
    assert int(morton_encode(np.array([[1, 0]], dtype=np.uint64))[0]) == 1
    assert int(morton_encode(np.array([[0, 1]], dtype=np.uint64))[0]) == 2
    assert int(morton_encode(np.array([[3, 3]], dtype=np.uint64))[0]) == 15
    assert int(morton_encode(np.array([[1, 0, 0]], dtype=np.uint64))[0]) == 1
    assert int(morton_encode(np.array([[0, 0, 1]], dtype=np.uint64))[0]) == 4
    with pytest.raises(ValueError):
        morton_encode(np.array([[2**21, 0, 0]], dtype=np.uint64))
    with pytest.raises(ValueError):
        morton_encode(np.array([[2**32, 0]], dtype=np.uint64))


def _coverage(tree, shape):
    count = np.zeros(shape, dtype=np.int64)
    for leaf in tree.leaves():
        count[tree.leaf_slices(leaf)] += 1
    return count


CASES = [((16, 16), 4), ((10, 7), 4), ((5, 9, 6), 2), ((33,), 8), ((1, 1), 1), ((3, 50), 8)]


@pytest.mark.parametrize("shape,patch", CASES)
def test_uniform_tree_covers_every_value_once(shape, patch):
    t = RegionTree.uniform(shape, patch)
    assert np.all(_coverage(t, shape) == 1)
    keys = [(lf[1] << (len(shape) * (t.root_level - lf[0]))) for lf in t.leaves()]
    assert keys == sorted(keys)


def test_uniform_drops_padding_leaves():
    t = RegionTree.uniform((5, 5), 2)  # padded to 8, cells of 2: 3x3 cells in range
    assert len(t.leaves()) == 9


def test_serialize_round_trip():
    t = RegionTree.uniform((20, 13), 4)
    first = t.leaves()[3]
    t.split(first)
    last = t.leaves()[-1]
    t.split(last)
    data = t.serialize()
    t2 = RegionTree.deserialize(data, (20, 13))
    assert t2.leaves() == t.leaves()
    assert np.all(_coverage(t2, (20, 13)) == 1)
    assert t2.serialize() == data


def test_single_leaf_and_fully_split_tree():
    t = RegionTree.uniform((8, 8), 8)
    assert len(t.leaves()) == 1
    assert RegionTree.deserialize(t.serialize(), (8, 8)).leaves() == t.leaves()
    f = RegionTree.uniform((8, 8), 1)
    assert len(f.leaves()) == 64
    assert RegionTree.deserialize(f.serialize(), (8, 8)).leaves() == f.leaves()
    with pytest.raises(ValueError):
        f.split(f.leaves()[0])  # cannot split a unit cell
    with pytest.raises(ValueError):
        t.split((9, 9))  # not a leaf


def test_split_children_and_slices_clipped():
    t = RegionTree.uniform((5, 5), 8)
    assert t.leaf_slices(t.leaves()[0]) == (slice(0, 5), slice(0, 5))
    kids = t.split(t.leaves()[0])
    assert len(kids) == 4  # 4x4 cells all intersect 5x5
    assert np.all(_coverage(t, (5, 5)) == 1)
    t2 = RegionTree.uniform((5, 1), 8)
    kids = t2.split(t2.leaves()[0])
    assert len(kids) == 2  # the other two children lie wholly in the padding


def test_kdtree_leaves_partition_points_and_serialize():
    pts = np.random.default_rng(3).random((200, 2))
    kd = KdTree(pts, leaf_size=16)
    leaves = kd.leaves()
    allidx = np.sort(np.concatenate(leaves))
    assert np.array_equal(allidx, np.arange(200))
    assert all(1 <= len(lf) <= 16 for lf in leaves)
    data = kd.serialize()
    kd2 = KdTree.deserialize(data, pts)
    assert all(np.array_equal(a, b) for a, b in zip(kd.leaves(), kd2.leaves()))
    assert len(kd2.leaves()) == len(leaves)


def test_kdtree_deterministic_with_ties():
    pts = np.zeros((33, 3))
    a = [lf.tolist() for lf in KdTree(pts, 4).leaves()]
    b = [lf.tolist() for lf in KdTree(pts.copy(), 4).leaves()]
    assert a == b
    one = KdTree(pts, 100)
    assert len(one.leaves()) == 1
    assert KdTree.deserialize(one.serialize(), pts).leaves()[0].tolist() == list(range(33))


def test_point_order():
    g = Domain.grid((4, 5))
    assert np.array_equal(point_order(g), np.arange(20))
    ll = Domain.latlon(np.arange(3.0), np.arange(4.0))
    assert np.array_equal(point_order(ll), np.arange(12))
    pts = np.random.default_rng(5).random((100, 2))
    o = point_order(Domain.pointcloud(pts))
    assert np.array_equal(np.sort(o), np.arange(100))
    assert np.array_equal(o, point_order(Domain.pointcloud(pts.copy())))
    # Morton locality: consecutive points are on average closer than random order
    d_m = np.linalg.norm(np.diff(pts[o], axis=0), axis=1).mean()
    d_r = np.linalg.norm(np.diff(pts, axis=0), axis=1).mean()
    assert d_m < d_r
    same = Domain.pointcloud(np.zeros((6, 3)))
    assert np.array_equal(point_order(same), np.arange(6))
