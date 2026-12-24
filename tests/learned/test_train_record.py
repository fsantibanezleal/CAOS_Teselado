"""The training record: the validation curve, the timings, the patch-mean reference, and the single-domain state."""
import os
import platform
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

import torch  # noqa: E402
from learned_cases import PARAMS, field_on, make_domain, train_fields  # noqa: E402

import teselado.learned as learned  # noqa: E402
from teselado.codecs import get  # noqa: E402
from teselado.domain import Domain  # noqa: E402
from teselado.learned.base import LearnedCodec  # noqa: E402
from teselado.learned.checkpoint import TRAINING_KEYS  # noqa: E402
from teselado.learned.setfield import SetFieldCodec  # noqa: E402

TINY_TESS = {"width": 32, "siren_width": 16, "p_max": 16, "p_min": 4, "l_max": 128, "l_min": 16}

# the state hashes below were recorded on this platform; torch rounds differently elsewhere, so they are checked
# there only (TESELADO_TEST_PLATFORM_KEY overrides the key read on this machine, a helper to prove the guard skips)
PIN_PLATFORM = ("win32", "AMD64", "2.16.0+cpu")
# recorded before per-field domains existed, with the 2 torch threads of conftest.py
PIN_SETFIELD_GRID = "4770894eca401a50f91e61c23c9e0c36d86b80a0f7b46bc92edda60572acb8aa"
PIN_TESSELLATION_MESH = "8c5177b502c13abe3be87d58f30c362ddeba9452cc2cbbaa77b9390fbe638799"


def _platform_key() -> tuple:
    forced = os.environ.get("TESELADO_TEST_PLATFORM_KEY")
    return tuple(forced.split("|")) if forced else (sys.platform, platform.machine(), torch.__version__)


def _tiny_fit(cid="set-field", steps=6, eval_every=2):
    dom = make_domain("grid")
    params = PARAMS["set-field"] if cid == "set-field" else TINY_TESS
    codec = get(cid, **params)
    rec = codec.fit(train_fields(6), dom, steps=steps, batch=8, lr=1e-3, warmup=2, seed=1, eval_every=eval_every)
    return codec, dom, rec


@pytest.mark.parametrize("cid", ["set-field", "tessellation", "fsq"])
def test_fit_record_has_the_curve(cid):
    dom = make_domain("grid")
    params = {"set-field": PARAMS["set-field"], "tessellation": TINY_TESS, "fsq": PARAMS["fsq"]}[cid]
    rec = get(cid, **params).fit(train_fields(6), dom, steps=6, batch=4, lr=1e-3, warmup=2, seed=1, eval_every=2)
    curve = rec["curve"]
    assert [s for s, _ in curve] == [2, 4, 6]
    assert all(isinstance(s, int) and isinstance(v, float) and np.isfinite(v) for s, v in curve)
    best = min(v for _, v in curve)
    assert rec["val_rel_l2"] == best
    assert rec["selected_step"] == next(s for s, v in curve if v == best)


def test_fit_record_has_the_timings():
    _, _, rec = _tiny_fit()
    assert isinstance(rec["train_seconds"], float) and rec["train_seconds"] > 0
    assert isinstance(rec["eval_seconds"], float) and rec["eval_seconds"] >= 0


def test_mean_reference_in_the_record():
    # set-field on a grid: the patch mean is the mean of each 8 x 8 block, by hand
    dom = Domain.grid((32, 32))
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:32, 0:32] / 32.0
    val = (np.sin(6 * xx) + np.cos(5 * yy) + 0.1 * rng.standard_normal((32, 32))).astype(np.float32)
    train = [val * (1 + 0.1 * i) for i in range(3)]
    codec = get("set-field", **PARAMS["set-field"])
    rec = codec.fit(train, dom, steps=2, batch=4, lr=1e-3, warmup=1, seed=0, val_samples=[val], eval_every=1)
    v = val.astype(np.float64)
    blocks = v.reshape(4, 8, 4, 8).mean(axis=(1, 3))
    pred = np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1)
    want = np.linalg.norm(pred - v) / np.linalg.norm(v - v.mean())
    assert rec["val_rel_l2_mean"] == pytest.approx(want, rel=1e-9)
    assert 0 < rec["val_rel_l2_mean"] < 1

    # tessellation: the same by hand over the candidate sizes 16, 8 and 4, averaged over the depths
    codec = get("tessellation", **TINY_TESS)
    rec = codec.fit(train, dom, steps=2, batch=4, lr=1e-3, warmup=1, seed=0, val_samples=[val], eval_every=1)
    rels = []
    for p in (16, 8, 4):
        b = v.reshape(32 // p, p, 32 // p, p).mean(axis=(1, 3))
        pr = np.repeat(np.repeat(b, p, axis=0), p, axis=1)
        rels.append(np.linalg.norm(pr - v) / np.linalg.norm(v - v.mean()))
    assert rec["val_rel_l2_mean"] == pytest.approx(float(np.mean(rels)), rel=1e-9)

    # the grid codecs do not carry it
    rec = get("fsq", **PARAMS["fsq"]).fit(train_fields(6), make_domain("grid"), steps=2, batch=4, lr=1e-3,
                                          warmup=1, eval_every=1)
    assert "val_rel_l2_mean" not in rec


def test_checkpoint_ignores_the_new_keys(tmp_path):
    codec, _, rec = _tiny_fit()
    assert {"curve", "train_seconds", "eval_seconds", "val_rel_l2_mean"} <= set(rec)
    ck = learned.save_checkpoint(codec, tmp_path / "c.pt")
    assert set(ck.training) == set(TRAINING_KEYS)
    assert set(ck.metrics) <= {"val_rel_l2", "codebook_usage", "perplexity"}
    again = learned.load_checkpoint(tmp_path / "c.pt", ck.sha256, ck.bytes)
    assert not ({"curve", "train_seconds", "eval_seconds", "val_rel_l2_mean"} & set(again.training_record))


def test_single_domain_state_unchanged(monkeypatch):
    """The state of a short fit with one Domain equals the hash recorded before per-field domains existed. That hash
    was recorded when set-field scaled by the value range, so the fit keeps the range here (the scale of set-field is
    tested in test_set_field_scale.py)."""
    if _platform_key() != PIN_PLATFORM:
        pytest.skip(f"the state pins were recorded on {PIN_PLATFORM}: they are platform-specific (rounding of torch)")
    monkeypatch.setattr(SetFieldCodec, "_scale_range", LearnedCodec._scale_range)
    c = get("set-field", **PARAMS["set-field"])
    r = c.fit(train_fields(6), make_domain("grid"), steps=24, batch=8, lr=1e-3, warmup=4, seed=5, eval_every=8)
    assert c.state_sha256 == PIN_SETFIELD_GRID and r["selected_step"] == 24
    dom = make_domain("mesh2d")
    c = get("tessellation", **TINY_TESS)
    r = c.fit([field_on(dom, seed=s) for s in range(5)], dom, steps=12, batch=6, lr=2e-3, warmup=3, seed=5,
              eval_every=4)
    assert c.state_sha256 == PIN_TESSELLATION_MESH and r["selected_step"] == 12
