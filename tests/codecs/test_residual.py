import numpy as np
import pytest

import teselado.codecs as codecs
from teselado.codecs import NotApplicableError
from teselado.codecs.residual import (
    assemble_patches,
    code_residual,
    decode_means,
    decode_residual,
    encode_means,
    extract_patches,
    patch_grid,
)
from teselado.description import StreamSpec
from teselado.quantize import dual_quantize


def test_not_applicable_error_is_a_value_error_and_exported():
    assert issubclass(NotApplicableError, ValueError)
    assert codecs.NotApplicableError is NotApplicableError
    with pytest.raises(ValueError, match="mesh"):
        raise NotApplicableError("no patches on a mesh")


@pytest.mark.parametrize("eps", [1e-1, 1e-3, 1e-5])
def test_code_and_decode_residual_hold_the_bound(eps):
    rng = np.random.default_rng(0)
    u = rng.normal(size=(40, 30))
    p = u + 0.3 * rng.normal(size=u.shape)
    streams = code_residual(u, p, eps)
    assert [type(s) for s in streams] == [StreamSpec]
    s = streams[0]
    assert (s.name, s.role, s.coder, s.count) == ("residual", "residual", "ans-static", u.size)
    out = decode_residual(p, {s.name: s.data}, eps)
    assert out.shape == u.shape and out.dtype == np.float64
    assert np.abs(out - u).max() <= eps * (1 + 1e-12)


def test_zero_prediction_is_plain_dual_quantization():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(17, 9))
    s = code_residual(u, np.zeros_like(u), 0.01)[0]
    out = decode_residual(np.zeros_like(u), {"residual": s.data}, 0.01)
    assert np.array_equal(out, dual_quantize(u, 0.01) * 0.02)


def test_residual_shape_mismatch_and_missing_stream():
    with pytest.raises(ValueError):
        code_residual(np.zeros(4), np.zeros(5), 0.1)
    with pytest.raises(ValueError, match="residual"):
        decode_residual(np.zeros(4), {}, 0.1)


@pytest.mark.parametrize("shape,P", [((16, 16), 8), ((13, 21), 8), ((19,), 4), ((9, 10, 11), 4), ((5, 5), 8)])
def test_patch_extract_assemble_round_trip(shape, P):
    rng = np.random.default_rng(2)
    x = rng.normal(size=shape)
    grid = patch_grid(shape, P)
    assert grid == tuple(-(-n // P) for n in shape)
    patches = extract_patches(x, P)
    assert patches.shape == (int(np.prod(grid)), P ** len(shape))
    assert np.array_equal(assemble_patches(patches, shape, P), x)
    # zero padding: the padded cells of the last patches are zero
    if shape == (13, 21):
        full = patches.reshape(grid + (P, P))
        assert np.all(full[-1, :, 5:, :] == 0.0)


@pytest.mark.parametrize("grid", [(7,), (5, 6), (3, 4, 5)])
def test_means_round_trip_is_exact_in_integers(grid):
    rng = np.random.default_rng(3)
    means = rng.normal(size=int(np.prod(grid)))
    eps = 1e-3
    data, hat = encode_means(means, grid, eps)
    assert np.abs(hat - means).max() <= eps * (1 + 1e-12)
    assert np.array_equal(decode_means(data, grid, eps), hat)
