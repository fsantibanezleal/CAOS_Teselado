import numpy as np
from codec_cases import PARAMS, field_for, make_domain

from teselado.codecs import get
from teselado.domain import Domain


def _tiled(shape, seed=0, noise=0.2):
    """Tiled copies of 4 random 8x8 patterns plus small noise (noise is a fraction of eps via the caller)."""
    rng = np.random.default_rng(seed)
    pats = rng.normal(size=(4, 8, 8))
    which = rng.integers(0, 4, size=(shape[0] // 8, shape[1] // 8))
    x = np.block([[pats[which[i, j]] for j in range(which.shape[1])] for i in range(which.shape[0])])
    return x, rng


def test_sz3_beats_zstd_on_a_smooth_field():
    dom = make_domain("grid2")
    x = field_for(dom, dtype="float32")
    eps = 1e-3 * float(x.max() - x.min())
    sz3 = get("sz3").encode(x, dom, eps).bpv
    zstd = get("zstd").encode(x, dom, eps).bpv
    print(f"rate smooth 2D float32 eps 1e-3: sz3 {sz3:.3f} bpv, zstd {zstd:.3f} bpv")
    assert sz3 < zstd


def test_patch_codecs_beat_lorenzo_on_tiled_patterns():
    shape = (192, 128)
    x, rng = _tiled(shape)
    eps = 1e-3 * float(x.max() - x.min())
    x = x + 0.2 * eps * rng.standard_normal(shape)
    dom = Domain.grid(shape)
    lor = get("lorenzo").encode(x, dom, eps).bpv
    out = {}
    for cid in ("patch-pca", "shape-gain-vq"):
        c = get(cid, **PARAMS.get(cid, {}))
        y, r2 = _tiled(shape, seed=0)
        c.fit([y + 0.2 * eps * r2.standard_normal(shape)], dom)
        out[cid] = c.encode(x, dom, eps).bpv
    out["legendre"] = get("legendre").encode(x, dom, eps).bpv
    print(f"rate tiled eps 1e-3: lorenzo {lor:.3f}, " + ", ".join(f"{k} {v:.3f}" for k, v in out.items()))
    assert out["patch-pca"] < lor and out["shape-gain-vq"] < lor
