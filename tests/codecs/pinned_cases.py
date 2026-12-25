"""Descriptions written by release 0.1.3 (the branch base of the offset mechanism) and the arrays they decode to.

``python tests/codecs/pinned_cases.py`` rewrites them; run it only on the code whose output they pin.
``python tests/codecs/pinned_cases.py double`` writes the ``double-*`` files alone."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from teselado.codecs import get
from teselado.description import Description
from teselado.domain import Domain

PINNED = Path(__file__).resolve().parent / "pinned"
TINY = {
    "vqvae": {"downsample": 4, "width": 8, "latent_dim": 8, "codebook_size": 32},
    "fsq": {"downsample": 4, "width": 8},
    "rfsq": {"downsample": 4, "width": 8},
    "set-field": {"width": 16, "siren_width": 8, "patch": 8, "leaf": 64},
    "tessellation": {"width": 16, "siren_width": 8, "p_max": 16, "p_min": 8, "l_max": 128, "l_min": 64},
    "shape-gain-vq": {"codebook_bits": 3},
    "patch-pca": {"max_components": 8},
}
LEARNED = ("vqvae", "fsq", "rfsq", "set-field", "tessellation", "tesela")
FITTED = ("patch-pca", "shape-gain-vq")


def field(shape, seed=3, noise=0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.zeros(shape)
    for k, g in enumerate(np.meshgrid(*[np.linspace(0.0, 1.0, n) for n in shape], indexing="ij")):
        f += np.sin(2.0 * np.pi * (k + 1.5) * g) + 0.5 * np.cos(7.0 * g + k)
    return (f + noise * rng.standard_normal(shape)).astype("float32")


def mesh() -> Domain:
    rng = np.random.default_rng(3)
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, 12), np.linspace(0.0, 1.5, 14), indexing="ij")
    pts = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1) + 0.004 * rng.standard_normal((168, 2))
    idx = np.arange(168).reshape(12, 14)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    tri = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    return Domain.mesh2d(pts, tri)


def domain_of(kind: str) -> Domain:
    return Domain.grid((24, 32)) if kind == "grid" else mesh()


def field_of(domain: Domain) -> np.ndarray:
    if domain.shape is not None:
        return field(domain.shape)
    p = domain.points()
    return (1.0 + np.sin(5 * p[:, 0]) + p[:, 1]).astype("float32")


# name: (codec id, domain kind, codec parameters)
PLAIN = {
    "lorenzo-grid": ("lorenzo", "grid", {}),
    "lorenzo-mesh": ("lorenzo", "mesh", {}),
    "legendre-grid": ("legendre", "grid", {}),
    "legendre-mesh": ("legendre", "mesh", {}),
    "patch-pca-grid": ("patch-pca", "grid", {}),
    "shape-gain-vq-grid": ("shape-gain-vq", "grid", {}),
    "vqvae-grid": ("vqvae", "grid", {}),
    "fsq-grid": ("fsq", "grid", {}),
    "rfsq-grid": ("rfsq", "grid", {}),
    "set-field-grid": ("set-field", "grid", {}),
    "set-field-mesh": ("set-field", "mesh", {}),
    "tessellation-grid": ("tessellation", "grid", {}),
    "tessellation-mesh": ("tessellation", "mesh", {}),
}
# projections of the certified recovery: (codec id, domain kind, parameters)
CERTIFIED = {
    "certified-default": ("certified", "grid", {"block": 8}),
    "certified-means": ("certified", "grid", {"block": 8, "beta": 0.05, "anchor": "means"}),
    "certified-k3": ("certified", "grid", {"block": 8, "beta": 0.08, "anchor": "none", "functionals": 3}),
    "certified-mesh": ("certified", "mesh", {"block": 4, "beta": 0.05, "anchor": "none"}),
    "tesela-grid": ("tesela", "grid", {"block": 8, "beta": 0.05}),
}


def make(cid: str, params: dict, domain: Domain, state: Path | None = None):
    """A codec ready for the domain: trainable ones load ``state`` or are created from the training fields."""
    if cid == "tesela":
        as_0_1_3 = {"residual_coding": "plain", "decoder_precision": "single"}
        base = make("tessellation", as_0_1_3, domain, state)
        from teselado.learned.tessellation import TeselaCodec

        return TeselaCodec.with_base(base, **params)
    if cid in LEARNED:
        import teselado.learned  # noqa: F401
    codec = get(cid, **{**TINY.get(cid, {}), **params})
    if cid in LEARNED or cid in FITTED:
        if state is not None and state.exists():
            codec.load_state(state)
        elif cid == "vqvae":  # an untrained codebook initialises itself on use, so a few steps fix it
            codec.fit([field(domain.shape, seed=s) for s in range(1, 5)], domain, steps=4, batch=2, warmup=1,
                      eval_every=4, seed=0)
        elif cid in LEARNED:
            codec.init_untrained(-2.0, 2.0, seed=5)
        else:
            codec.fit([field(domain.shape, seed=s) for s in range(1, 5)], domain, seed=0)
    return codec


def state_name(name: str, cid: str) -> Path | None:
    if cid == "tesela":
        return PINNED / "tessellation-grid.state"
    return PINNED / f"{name}.state" if cid in LEARNED or cid in FITTED else None


def bound(x: np.ndarray) -> float:
    return 1e-2 * float(x.max() - x.min())


def encode(name: str, table: dict, **extra):
    cid, kind, params = table[name]
    domain = domain_of(kind)
    x = field_of(domain)
    codec = make(cid, {**params, **extra}, domain, state_name(name, cid))
    kw = {"tau": 0.01 * bound(x) * 64} if table is CERTIFIED else {}
    return codec, domain, x, codec.encode(x, domain, bound(x), **kw)


# written by the default, decoder_precision "double"; the states are those of the files of 0.1.3 (a state does not
# depend on the precision), except the autoencoder's, which 0.1.3 did not pin
# every leaf of an untrained tessellation takes two quantizers, so that a decode runs the network
LEVELLED = {"adapt_levels": False, "fixed_levels": 2}
DOUBLE = {
    **{f"double-{n}": PLAIN[n] for n in ("vqvae-grid", "fsq-grid", "rfsq-grid", "set-field-grid", "set-field-mesh")},
    **{f"double-tessellation-{k}": ("tessellation", k, LEVELLED) for k in ("grid", "mesh")},
    "double-ae-predictor-grid": ("ae-predictor", "grid", {"width": 16}),
    "double-certified-rfsq": ("certified", "grid", {"block": 8, "base": "rfsq"}),
    "double-tesela-grid": CERTIFIED["tesela-grid"],
}


def _double_codec(name: str, domain: Domain):
    """The codec of a pinned double case, its state loaded."""
    cid, _, params = DOUBLE[name]
    if cid == "ae-predictor":
        import teselado.learned  # noqa: F401

        codec = get(cid, **params)
        state = PINNED / f"{name}.state"
        if state.exists():
            codec.load_state(state)
        else:
            codec.fit([field(domain.shape, seed=s) for s in range(1, 9)], domain, steps=60, batch=8, warmup=10,
                      eval_every=60, lr=3e-3, seed=0)
            codec.save_state(state)
        return codec
    if cid == "certified":
        from teselado.certify import CertifiedCodec

        base = make("rfsq", {}, domain, PINNED / "rfsq-grid.state")
        return CertifiedCodec.with_base(base, block=params["block"])
    if cid == "tesela":
        from teselado.learned.tessellation import TeselaCodec

        base = make("tessellation", LEVELLED, domain, PINNED / "tessellation-grid.state")
        return TeselaCodec.with_base(base, **params)
    return make(cid, params, domain, PINNED / f"{name.removeprefix('double-')}.state")  # the states of 0.1.3


def read_double(name: str):
    domain = domain_of(DOUBLE[name][1])
    return _double_codec(name, domain), domain, Description.from_bytes((PINNED / f"{name}.tsd").read_bytes())


def write_double() -> None:
    """The pinned files of the new default; the files of 0.1.3 stay as they are."""
    for name, (cid, kind, _) in DOUBLE.items():
        domain = domain_of(kind)
        x = field_of(domain)
        codec = _double_codec(name, domain)
        eps = 0.2 * float(x.max() - x.min()) if cid == "ae-predictor" else bound(x)
        kw = {"tau": 0.01 * eps * 64} if cid in ("certified", "tesela") else {}
        desc = codec.encode(x, domain, eps, **kw)
        (PINNED / f"{name}.tsd").write_bytes(desc.to_bytes())
        np.save(PINNED / f"{name}.npy", codec.decode(desc, domain))


def main() -> None:
    if sys.argv[1:] == ["double"]:
        write_double()
        return
    PINNED.mkdir(exist_ok=True)
    for table in (PLAIN, CERTIFIED):
        for name, (cid, kind, params) in table.items():
            codec, domain, x, desc = encode(name, table)
            st = state_name(name, cid)
            if st is not None and cid != "tesela":
                codec.save_state(st)
            (PINNED / f"{name}.tsd").write_bytes(desc.to_bytes())
            np.save(PINNED / f"{name}.npy", codec.decode(desc, domain))


if __name__ == "__main__":
    main()
