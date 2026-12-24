"""Per-field (mesh) training holds every training and validation domain's structures, built once before the timed
steps: build counts, no build inside a step, caches back to their bound after ``fit`` (also a raising one), and the
weights unchanged against the code before the fix."""
import os
import platform
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

from learned_cases import PARAMS, field_on, train_fields  # noqa: E402

from teselado.codecs import get  # noqa: E402
from teselado.domain import Domain  # noqa: E402
from teselado.learned import base as lbase  # noqa: E402
from teselado.learned.setfield import SetFieldCodec  # noqa: E402

TINY_TESS = {"width": 32, "siren_width": 16, "p_max": 16, "p_min": 4, "l_max": 128, "l_min": 16}
PARAMS_OF = {"set-field": {**PARAMS["set-field"], "leaf": 32}, "tessellation": TINY_TESS}
KW = dict(steps=6, batch=8, lr=2e-3, warmup=1, seed=1, eval_every=3)
N_TRAIN, N_VAL = 72, 8  # 80 distinct domains, more than the 64 of a default cache

# the platform the state pins below were recorded on (torch rounds differently elsewhere)
PIN_PLATFORM = ("win32", "AMD64", "2.16.0+cpu")
# recorded on the code of develop a7bac72 (before the per-field prebuild), 2 torch threads; set-field then scaled by the
# value range, so the pinned fits keep the range (its scale is tested in test_set_field_scale.py)
PINS = {
    "set-field-mesh": "f0f969ed891929f8d3e06591867447fd348c37d143a7ef5467ca2bdd2d2fae46",
    "tessellation-mesh": "847417fef1d7646d522152c56c695d6be9435e91a2485f4102d833441e3c0ab6",
    "set-field-grid": "57c3eeb4c2c241f34f881b51cc6134ed4aea572b10ba4b988a2e26feea899f4c",
    "fsq-grid": "10cd2e1e24126d6b177b684510014d7e255c0b9839a4ab6ce32b07d9492f0285",
}


def _platform_key() -> tuple:
    forced = os.environ.get("TESELADO_TEST_PLATFORM_KEY")
    return tuple(forced.split("|")) if forced else (sys.platform, platform.machine(), torch.__version__)


def cloud(n: int, seed: int) -> Domain:
    return Domain.pointcloud(np.random.default_rng(seed).random((n, 2)))


def meshes(count: int, base: int = 500):
    doms = [cloud(120 + (i % 7) * 15, base + i) for i in range(count)]
    return doms, [field_on(d, seed=base + i) for i, d in enumerate(doms)]


def caches(codec):
    return [v for v in vars(codec).values() if isinstance(v, lbase.DomainCache)]


class Spy:
    """Counts the structure builds of every DomainCache and flags those that happen inside a training step."""

    def __init__(self, monkeypatch, codec):
        self.builds = 0
        self.in_step = 0
        self.max_bound = 0
        self.stepping = False
        real_get = lbase.DomainCache.get
        spy = self

        def get(cache, key, build):
            def counted():
                spy.builds += 1
                spy.in_step += int(spy.stepping)
                return build()

            return real_get(cache, key, counted)

        monkeypatch.setattr(lbase.DomainCache, "get", get)
        real_batch, real_loss = codec._train_batch, codec._train_loss

        def batch(*a, **k):
            spy.stepping = True
            spy.max_bound = max([spy.max_bound, *(c.maxsize for c in caches(codec))])
            try:
                return real_batch(*a, **k)
            finally:
                spy.stepping = False

        monkeypatch.setattr(codec, "_train_batch", batch)
        self.real_loss = real_loss


def fit_meshes(codec, n_train=N_TRAIN, n_val=N_VAL, **kw):
    doms, fields = meshes(n_train + n_val)
    return codec.fit(fields[:n_train], doms[:n_train], val_samples=fields[n_train:], val_domains=doms[n_train:],
                     **{**KW, **kw})


@pytest.mark.parametrize("cid", ["set-field", "tessellation"])
def test_each_domain_built_once_before_the_steps(cid, monkeypatch):
    codec = get(cid, **PARAMS_OF[cid])
    spy = Spy(monkeypatch, codec)
    fit_meshes(codec)
    # set-field holds one tessellation per domain; the tessellation codec a tree, the points and the context
    per_domain = 1 if cid == "set-field" else 3
    assert spy.builds == per_domain * (N_TRAIN + N_VAL)
    assert spy.in_step == 0
    assert spy.max_bound >= N_TRAIN + N_VAL  # the caches were raised for the run


@pytest.mark.parametrize("cid", ["set-field", "tessellation"])
def test_caches_back_to_their_bound(cid):
    codec = get(cid, **PARAMS_OF[cid])
    fit_meshes(codec)
    for c in caches(codec):
        assert c.maxsize == 64 and len(c) <= 64


@pytest.mark.parametrize("cid", ["set-field", "tessellation"])
def test_caches_back_to_their_bound_after_a_raising_fit(cid, monkeypatch):
    codec = get(cid, **PARAMS_OF[cid])

    def boom(module, batch):
        raise RuntimeError("stop in the loop")

    monkeypatch.setattr(codec, "_train_loss", boom)
    with pytest.raises(RuntimeError, match="stop in the loop"):
        fit_meshes(codec)
    for c in caches(codec):
        assert c.maxsize == 64 and len(c) <= 64


def test_cache_reserve_and_restore():
    c = lbase.DomainCache(4)
    c.reserve(10)
    for i in range(10):
        c.get(i, lambda i=i: i)
    assert len(c) == 10 and c.maxsize == 10
    c.reserve(2)  # never lowers
    assert c.maxsize == 10
    c.restore()
    assert c.maxsize == 4 and len(c) == 4
    assert list(c._items) == [6, 7, 8, 9]  # the most recently used stay


def _state_after(cid, per_field):
    codec = get(cid, **PARAMS_OF[cid]) if cid != "fsq" else get("fsq", **PARAMS["fsq"])
    if per_field:
        doms, fields = meshes(8)
        codec.fit(fields[:6], doms[:6], val_samples=fields[6:], val_domains=doms[6:], steps=12, batch=8, lr=2e-3,
                  warmup=2, seed=2, eval_every=6)
    else:
        dom = Domain.grid((32, 32))
        codec.fit(train_fields(6, (32, 32)), dom, steps=12, batch=8, lr=2e-3, warmup=2, seed=2, eval_every=6)
    return codec.state_sha256


@pytest.mark.parametrize(
    "pin,cid,per_field",
    [("set-field-mesh", "set-field", True), ("tessellation-mesh", "tessellation", True),
     ("set-field-grid", "set-field", False), ("fsq-grid", "fsq", False)],
)
def test_weights_unchanged_by_the_fix(pin, cid, per_field, monkeypatch):
    if _platform_key() != PIN_PLATFORM:
        pytest.skip(f"the state pin was recorded on {PIN_PLATFORM}: it is platform-specific (rounding of torch)")
    monkeypatch.setattr(SetFieldCodec, "_scale_range", lbase.LearnedCodec._scale_range)
    assert _state_after(cid, per_field) == PINS[pin]


@pytest.mark.parametrize("cid", ["set-field", "tessellation"])
def test_weights_do_not_depend_on_the_cache_bound(cid, monkeypatch):
    """Platform independent: the same fit with the caches kept at 64 (no reserve, the code before the fix) gives the
    same state."""
    a = _state_after(cid, True)
    monkeypatch.setattr(lbase.DomainCache, "reserve", lambda self, n: None)
    monkeypatch.setattr(type(get(cid, **PARAMS_OF[cid])), "_prebuild", lambda *a, **k: None, raising=False)
    assert _state_after(cid, True) == a
