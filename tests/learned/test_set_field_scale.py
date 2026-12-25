"""The scale of set-field: deviations scaled by their RMS over the training fields (not by the value range), the other
learned codecs unchanged, older models decoding the same bytes and the per-codec training fingerprint."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import textwrap

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

from learned_cases import (  # noqa: E402
    PARAMS,
    eps_of,
    field_on,
    make_domain,
    train_fields,
    unit_points,
    wave_field,
)

import teselado.learned as learned  # noqa: E402
from teselado.codecs import get  # noqa: E402
from teselado.domain import Domain  # noqa: E402
from teselado.learned.base import LearnedCodec  # noqa: E402
from teselado.learned.setfield import SetFieldCodec  # noqa: E402
from teselado.tree import KdTree  # noqa: E402

TINY_TESS = {"width": 32, "siren_width": 16, "p_max": 16, "p_min": 4, "l_max": 128, "l_min": 16}
SF = {**PARAMS["set-field"], "leaf": 32}  # patch 8 on grids, at most 32 points per leaf on meshes and point clouds
OTHER = ("vqvae", "fsq", "rfsq", "ae-predictor", "tessellation", "tesela")

# the platform the pins below were recorded on (torch rounds differently elsewhere)
PIN_PLATFORM = ("win32", "AMD64", "2.16.0+cpu")
PIN_ENGINE_VERSION = "0.1.0"  # written into the header before hashing, so a release does not move the byte pin
# every pin was recorded on the code of develop 4d0ef0a (0.01.002), before the scaling hook, with 2 torch threads
PINS_OTHER: dict[str, tuple[str, str]] = {
    "vqvae": (
        "1feb3ee9d75b4ee1f8bc941aaaf546dec2b23254eb26e8aeb988f1e3be2e3d89",
        "94caf3f8e4287873b5fa468e818018cc9230723f8875b3a79b2903b3da029ee1",
    ),
    "fsq": (
        "c5743226d1717d8297e6e88a1e30fc0abfd599a34345d3c2310ff908ace569c4",
        "73c923c058e6a03c384cdd7be721a6d56fe8512cc3770d93d6c9f79c7ab37319",
    ),
    "rfsq": (
        "4ca486e1ac16338d21e177275b89c5d95fc51a59057f8d2b6e5279899bf21feb",
        "e036d6cdbe2e357f3e71e7bcb7ea8f325cc975552bfd9fbd7a233ce742457d5f",
    ),
    "ae-predictor": (
        "b50386d7cc02a75e47abc77a3d728658be8f966e1ef9dd37bf6b3b83b5caec05",
        "68693cb4376ab4c84c676c2086df0d10b6980937274f75b1f82929fc854be23d",
    ),
    "tessellation": (
        "b31fce6375ed5ae638a75fff7a0d48abea3c98dbc82afea5b6ae6dbb24a91f5d",
        "63c84c8a1cd381dbc6359a5eedf6492a60d3e2397d31dca7d1605f96efa2516a",
    ),
    "tesela": (
        "b31fce6375ed5ae638a75fff7a0d48abea3c98dbc82afea5b6ae6dbb24a91f5d",
        "63c84c8a1cd381dbc6359a5eedf6492a60d3e2397d31dca7d1605f96efa2516a",
    ),
}  # codec id: (state_sha256, sha256 of the training record)
PINS_OLD: dict[str, tuple[str, str, str]] = {
    "grid": (
        "2ec1698b1a2accb6b18b868b41293c20590b5440e3909faaeb49c116b42258d3",
        "2dea20307da87989baffe04e62d4ebcd22eb21a0d71dd2520527e3919aeb1177",
        "c7d163824764c609ae3a45ee1c0eb5f1bdb51a79263db363facf04e1ff8309a8",
    ),
    "mesh2d": (
        "2ec1698b1a2accb6b18b868b41293c20590b5440e3909faaeb49c116b42258d3",
        "1bfe17964d6f218e0e30e89150acb0867a10db216b21c57e22092104c20d2080",
        "ad4c85c12bb0b230bc67e72cc4a424d37abbab65559c19cc96ca49cdf9fb6892",
    ),
}  # domain kind: (state_sha256, description, decoded values)


def _platform_key() -> tuple:
    forced = os.environ.get("TESELADO_TEST_PLATFORM_KEY")
    return tuple(forced.split("|")) if forced else (sys.platform, platform.machine(), torch.__version__)


def _pinned_platform() -> None:
    if _platform_key() != PIN_PLATFORM:
        pytest.skip(f"the pins were recorded on {PIN_PLATFORM}: they are platform-specific (rounding of torch)")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# the deviation scale --------------------------------------------------------------------------------------------------
def direct_s(fields, domains, patch=8, leaf=32) -> float:
    """The definition, patch by patch with no padded arrays: RMS of the deviations from each patch's own mean."""
    total, count = 0.0, 0
    for f, dom in zip(fields, domains):
        a = np.asarray(f, dtype=np.float64)
        if dom.shape is not None:
            H, W = dom.shape
            patches = [a[r : r + patch, c : c + patch].reshape(-1) for r in range(0, H, patch)
                       for c in range(0, W, patch)]
        else:
            patches = [a[lf] for lf in KdTree(dom.points(), leaf).leaves()]
        for p in patches:
            d = p - p.mean()
            total += float((d * d).sum())
            count += d.size
    return (total / count) ** 0.5


def scale_of(fields, domain) -> float:
    codec = get("set-field", **SF)
    lo, hi = codec._scale_range([np.asarray(f) for f in fields], domain, -7.0, 9.0)
    assert lo == -hi and isinstance(lo, float) and isinstance(hi, float)
    return hi


def grid_fields(shape=(37, 34), n=4):
    return [field_on(Domain.grid(shape), seed=s, stress=True) for s in range(n)]


def two_meshes():
    doms = [Domain.pointcloud(np.random.default_rng(1).random((301, 2))),
            Domain.pointcloud(np.random.default_rng(2).random((77, 2)) * 3.0)]
    fields = [field_on(doms[0], seed=1, stress=True), 5.0 * field_on(doms[1], seed=2)]
    return fields, doms


def test_s_on_a_grid_whose_sides_are_not_multiples_of_the_patch():
    fields = grid_fields()
    dom = Domain.grid((37, 34))
    assert scale_of(fields, dom) == pytest.approx(direct_s(fields, [dom] * len(fields)), rel=1e-12)


def test_s_takes_each_field_over_its_own_mesh():
    fields, doms = two_meshes()
    s = scale_of(fields, doms)
    assert s == pytest.approx(direct_s(fields, doms), rel=1e-12)
    assert s != pytest.approx(direct_s(fields[:1], doms[:1]), rel=1e-3)


def test_s_scales_with_the_fields_and_ignores_a_shift():
    fields, doms = two_meshes()
    fields = [f.astype(np.float64) for f in fields]
    s = scale_of(fields, doms)
    for c in (1e-6, 3.5, 1e6, -2.0):
        assert scale_of([c * f for f in fields], doms) == pytest.approx(abs(c) * s, rel=1e-12)
    assert scale_of([f + 1234.5 for f in fields], doms) == pytest.approx(s, rel=1e-10)


@pytest.mark.parametrize("value", [3.25, 0.1, -7.3e5, 0.0])
def test_constant_patches_give_s_one_and_the_fit_runs(value):
    dom = Domain.grid((37, 34))
    fields = [np.full((37, 34), value) for _ in range(5)]
    assert scale_of(fields, dom) == 1.0
    codec = get("set-field", **SF)
    rec = codec.fit(fields, dom, steps=2, batch=4, warmup=1, seed=0, eval_every=2)
    assert codec.lo_hi == (-1.0, 1.0) and (rec["lo"], rec["hi"]) == (-1.0, 1.0)
    assert np.isfinite(rec["final_train_loss"])


def test_s_of_float32_and_memory_mapped_fields(tmp_path):
    dom = Domain.grid((37, 34))
    f32 = grid_fields()
    f64 = [f.astype(np.float64) for f in f32]
    maps = []
    for i, f in enumerate(f32):
        np.save(tmp_path / f"{i}.npy", f)
        maps.append(np.load(tmp_path / f"{i}.npy", mmap_mode="r"))
    want = scale_of(f64, dom)
    assert scale_of(f32, dom) == pytest.approx(want, rel=1e-12)
    assert scale_of(maps, dom) == pytest.approx(want, rel=1e-12)


def test_a_non_finite_field_is_refused_before_the_scale(monkeypatch):
    def never(*args):
        raise AssertionError("the scale was computed over a non-finite field")

    monkeypatch.setattr(SetFieldCodec, "_scale_range", never)
    fields = train_fields(5)
    fields[1][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        get("set-field", **SF).fit(fields, make_domain("grid"), steps=2)


@pytest.mark.parametrize("meshes", [False, True])
def test_a_fit_stores_minus_s_and_s(meshes):
    if meshes:
        fields, doms = two_meshes()
    else:
        fields, doms = grid_fields(n=3), Domain.grid((37, 34))
    codec = get("set-field", **SF)
    rec = codec.fit(fields, doms, steps=2, batch=4, warmup=1, seed=0, eval_every=2)
    s = direct_s(fields, doms if meshes else [doms] * len(fields))
    assert codec.lo_hi == (-rec["hi"], rec["hi"])
    assert (rec["lo"], rec["hi"]) == codec.lo_hi
    assert rec["hi"] == pytest.approx(s, rel=1e-12)


def test_the_default_hook_returns_the_range():
    for cid in OTHER:
        if cid != "tesela":  # the certified wrapper trains its base, the tessellation codec
            assert type(get(cid))._scale_range is LearnedCodec._scale_range, cid
    assert get("fsq")._scale_range([], Domain.grid((8, 8)), -2.0, 5.0) == (-2.0, 5.0)


# the collapse ---------------------------------------------------------------------------------------------------------
def offset_fields(dom, n, seed0, offsets):
    return [(wave_field(unit_points(dom), np.random.default_rng(seed0 + i)) + offsets[i]).reshape(dom.shape)
            .astype(np.float32) for i in range(n)]


def test_a_large_range_no_longer_collapses_the_network(monkeypatch):
    """Smooth waves on offsets from -500 to 500: the range is about 900 times the deviation RMS. Scaled by the range the
    network stays at the patch means; scaled by the RMS it learns the deviations."""
    dom = Domain.grid((32, 32))
    train = offset_fields(dom, 12, 0, np.linspace(-500, 500, 12))
    val = offset_fields(dom, 4, 100, np.linspace(-400, 400, 4))
    s = direct_s(train, [dom] * len(train))
    assert max(f.max() for f in train) - min(f.min() for f in train) > 100 * s

    def ratio() -> float:
        codec = get("set-field", **PARAMS["set-field"])
        rec = codec.fit(train, dom, steps=2000, batch=32, lr=1e-3, warmup=50, seed=0, val_samples=val, eval_every=500)
        return rec["val_rel_l2"] / rec["val_rel_l2_mean"]

    scaled = ratio()
    monkeypatch.setattr(SetFieldCodec, "_scale_range", LearnedCodec._scale_range)
    by_range = ratio()
    print(f"val_rel_l2 over the patch means': by the RMS {scaled:.4f}, by the range {by_range:.4f}")
    assert abs(by_range - 1.0) < 0.01
    assert scaled < 0.9


# older models ---------------------------------------------------------------------------------------------------------
def old_model_bytes(kind: str, tmp_path) -> tuple[str, str, str]:
    """A checkpoint that stores a value range (-3, 5) and fixed weights, saved, loaded and used: its state hash, the
    description it writes and the values it decodes."""
    dom = make_domain(kind)
    x = field_on(dom, seed=70, stress=True)
    codec = get("set-field", **PARAMS["set-field"]).init_untrained(lo=-3.0, hi=5.0, seed=0)
    training = {"epochs": 1, "steps": 1, "batch": 1, "lr": 1e-3, "seed": 0, "device": "cpu", "precision": "fp32"}
    ck = learned.save_checkpoint(codec, tmp_path / f"{kind}.pt", training=training)
    again = learned.load_checkpoint(tmp_path / f"{kind}.pt", ck.sha256, ck.bytes)
    assert again.lo_hi == (-3.0, 5.0)
    again = again.variant(decoder_precision="single")  # the pins hold the earlier releases' bytes
    desc = again.encode(x, dom, eps_of(x, 0.01))
    desc.header["codec"]["engine_version"] = PIN_ENGINE_VERSION
    del desc.header["crc32"]  # the pinned bytes predate the seal of the header
    return again.state_sha256, _sha(desc.to_bytes()), _sha(again.decode(desc, dom).tobytes())


@pytest.mark.parametrize("kind", ["grid", "mesh2d"])
def test_a_checkpoint_with_a_range_codes_the_same_bytes(kind, tmp_path):
    _pinned_platform()
    assert old_model_bytes(kind, tmp_path) == PINS_OLD[kind]


# every other learned codec --------------------------------------------------------------------------------------------
def other_fit(cid: str) -> tuple[str, str]:
    params = TINY_TESS if cid in ("tessellation", "tesela") else PARAMS[cid]
    if cid == "tesela":
        codec = learned.TeselaCodec.with_base(get("tessellation", **params))
    else:
        codec = get(cid, **params)
    shape = (64, 64) if cid == "ae-predictor" else (37, 34)
    rec = codec.fit(train_fields(6, shape), Domain.grid(shape), steps=12, batch=8, lr=2e-3, warmup=2, seed=3,
                    eval_every=4)
    same = {k: v for k, v in rec.items() if k not in ("train_seconds", "eval_seconds")}
    return codec.state_sha256, _sha(json.dumps(same, sort_keys=True).encode())


@pytest.mark.parametrize("cid", OTHER)
def test_other_codecs_train_as_before(cid):
    _pinned_platform()
    assert other_fit(cid) == PINS_OTHER[cid]


# the fingerprint ------------------------------------------------------------------------------------------------------
def test_the_fingerprint_is_stated_per_codec():
    from teselado import training_abi

    assert training_abi.of("set-field") == (2, "0.1.3")
    for cid in OTHER:
        assert training_abi.of(cid) == (1, "0.1.1"), cid
    assert training_abi.of("no-such-codec") == (training_abi.TRAINING_ABI, training_abi.TRAINING_ABI_SINCE)
    assert (training_abi.TRAINING_ABI, training_abi.TRAINING_ABI_SINCE) == (1, "0.1.1")


def test_of_needs_no_torch():
    code = textwrap.dedent(
        """
        import sys
        from teselado.training_abi import of
        assert of("set-field") == (2, "0.1.3")
        assert "torch" not in sys.modules, "torch was imported"
        print("ok")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.stdout, r.stderr)
