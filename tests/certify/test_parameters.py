"""What a parameter does is either done or refused; a header naming what does not exist is a DescriptionError."""
from __future__ import annotations

import copy
import re

import numpy as np
import pytest
from field_helpers import resealed, smooth_field

from teselado.certify import OFFSET_LIMIT, recovery_inputs
from teselado.codecs import get
from teselado.description import Description, DescriptionError
from teselado.domain import Domain

DOM = Domain.grid((32, 32))


def _field(dtype="float64"):
    return smooth_field((32, 32), np.random.default_rng(5), noise=0.01, dtype=dtype)


def _setup(x):
    eps = 1e-2 * float(x.max() - x.min())
    return eps, 0.01 * eps * 64


WRAPPERS = ["certified", "lsq-projection", "tightened-bound", "running-budget", "restore", "offset-grid"]


@pytest.mark.parametrize("cid", WRAPPERS)
def test_a_header_naming_an_unknown_base_is_a_description_error(cid):
    x = _field()
    eps, tau = _setup(x)
    codec = get(cid, block=8)
    desc = codec.encode(x, DOM, eps, tau=tau)
    header = copy.deepcopy(desc.header)
    header["codec"]["params"]["base"] = "nope"
    bad = resealed(header, desc.streams)
    with pytest.raises(DescriptionError):
        codec.decode(bad, DOM)
    if cid == "certified":
        with pytest.raises(DescriptionError):
            recovery_inputs(bad, DOM)


@pytest.mark.parametrize("given", [{"beta": 0.05}, {"anchor": "none"}, {"offsets": 1}, {"target_prediction": "base"},
                                   {"functionals": 3}, {"base": "test-no-grid-params"}, {"mechanism": "projection"}])
@pytest.mark.parametrize("named", [{"offset_count": 7}, {"offset_choice": "rate"}])
def test_a_parameter_of_the_offsets_with_one_of_the_projection_is_refused_by_name(named, given):
    if given.get("base") == "test-no-grid-params":
        given = {"base": "zstd"}  # a base without a residual grid
    with pytest.raises(ValueError, match=next(iter(named))):
        get("certified", **named, **given)


def test_tesela_refuses_them_too():
    pytest.importorskip("vector_quantize_pytorch")
    import teselado.learned  # noqa: F401  (registers the learned codecs)

    with pytest.raises(ValueError, match="offset_count"):
        get("tesela", offset_count=7, beta=0.05)


def test_target_prediction_alone_selects_the_projection_under_auto():
    x = _field()
    eps, tau = _setup(x)
    p = get("certified", block=8, target_prediction="base").encode(x, DOM, eps, tau=tau).header["codec"]["params"]
    assert p["mechanism"] == "projection" and p["target_prediction"] == "base" and "offset_count" not in p
    assert get("certified", block=8).encode(x, DOM, eps, tau=tau).header["codec"]["params"]["mechanism"] == "offset"


@pytest.mark.parametrize("named", [{"offset_count": 6000}, {"offset_choice": "smallest-error"}])
def test_a_named_offset_parameter_selects_the_offsets_above_the_count_of_auto(named):
    x = _field()
    eps = 1e-2 * float(x.max() - x.min())
    codec = get("certified", block=8, delta=0.0, **named)
    desc = codec.encode(x, DOM, eps, tau=eps * 64 / 5000)
    p = desc.header["codec"]["params"]
    assert p["mechanism"] == "offset" and p["offset_count"] > 4096
    codec.decode(Description.from_bytes(desc.to_bytes()), DOM)
    recovery_inputs(desc, DOM)


@pytest.mark.parametrize("params", [{"mechanism": "offset"}, {"offset_choice": "rate"}])
def test_a_count_above_the_limit_names_the_count_the_tau_and_the_projection(params):
    x = _field()
    eps = 1e-2 * float(x.max() - x.min())
    codec = get("certified", block=8, delta=0.0, **params)
    with pytest.raises(ValueError, match="projection") as info:
        codec.encode(x, DOM, eps, tau=eps * 64 / 200_000)
    text = str(info.value)
    assert str(OFFSET_LIMIT) in text and re.search(r"needs (\d+) offsets", text)
    tau = float(re.search(r"tau of at least ([0-9.e+-]+)", text).group(1))
    desc = codec.encode(x, DOM, eps, tau=tau)
    assert desc.header["codec"]["params"]["offset_count"] <= OFFSET_LIMIT


def test_a_given_count_above_the_limit_is_refused():
    x = _field()
    eps, tau = _setup(x)
    for codec, kw in ((get("certified", offset_count=OFFSET_LIMIT + 1), {"tau": tau}),
                      (get("offset-grid", offset_count=OFFSET_LIMIT + 1), {})):
        with pytest.raises(ValueError, match=str(OFFSET_LIMIT)):
            codec.encode(x, DOM, eps, **kw)
    with pytest.raises(ValueError, match="tau of at least"):
        get("offset-grid", block=8, delta=0.0).encode(x, DOM, eps, tau=eps * 64 / 200_000)


def test_running_budget_refuses_base_params_it_would_not_record():
    for params in ({"residual_coding": "adaptive"}, {"state_sha256": "0" * 64}):
        with pytest.raises(ValueError, match="base"):
            get("running-budget", base_params=params)
    get("running-budget", base_params={})
    get("running-budget", base_params=get("running-budget").params["base_params"])


def test_offset_grid_refuses_tau_with_a_count():
    x = _field()
    eps, tau = _setup(x)
    with pytest.raises(ValueError, match="tau.*offset_count|offset_count.*tau"):
        get("offset-grid", block=8, offset_count=7).encode(x, DOM, eps, tau=tau)


@pytest.mark.parametrize("name, cid, params", [
    ("tau", "certified", {}), ("delta", "certified", {}), ("beta", "certified", {"beta": None}),
    ("tighten", "restore", {"tighten": None}), ("tighten", "running-budget", {"tighten": None}),
    ("tau", "offset-grid", {}), ("tau", "tightened-bound", {}), ("tau", "running-budget", {}),
])
def test_numpy_float32_numbers_are_accepted_and_recorded_as_floats(name, cid, params):
    x = _field("float32")
    eps, tau = _setup(x)
    value = {"tau": np.float32(tau), "delta": np.float32(1e-6), "beta": np.float32(0.05), "tighten": np.float32(2.0)}
    kw = {"tau": tau}
    if name in ("beta", "tighten"):
        params = {name: value[name]}
    else:
        params, kw = {}, {**kw, name: value[name]}
    desc = get(cid, block=8, **params).encode(x, DOM, eps, **kw)
    if name == "tau" and desc.header["conservation"] is not None:
        assert type(desc.header["conservation"]["tau"]) is float
        assert desc.header["conservation"]["tau"] == float(np.float32(tau))
    else:
        got = desc.header["codec"]["params"].get(name)
        assert got is None or (type(got) is float and got == float(value[name]))


@pytest.mark.parametrize("bad", [True, np.bool_(True), "1.0", None])
def test_what_is_not_a_number_is_still_refused(bad):
    x = _field()
    eps, _ = _setup(x)
    with pytest.raises(ValueError, match="tau"):
        get("certified").encode(x, DOM, eps, tau=bad)


def test_tightened_bound_works_over_a_trained_set_field():
    pytest.importorskip("torch")
    import teselado.learned  # noqa: F401  (registers the learned codecs)
    from teselado.conserve_baselines import TightenedBoundCodec

    base = get("set-field", width=32, siren_width=16, patch=8, leaf=64).init_untrained(-1.5, 1.5, seed=0)
    codec = TightenedBoundCodec.with_base(base, block=8)
    x = _field("float32")
    eps, tau = _setup(x)
    desc = codec.encode(x, DOM, eps, tau=tau)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), DOM)
    assert np.abs(y.astype(float) - x).max() <= eps
    assert desc.header["codec"]["params"]["base_params"]["state_sha256"] == base.state_sha256


@pytest.mark.parametrize("cid, kw", [("certified", {}), ("certified", {"mechanism": "projection", "beta": 0.05}),
                                     ("certified", {"offset_choice": "smallest-error"}),
                                     ("certified", {"target_prediction": "neighbors"}), ("lsq-projection", {})])
def test_a_codec_built_from_the_params_of_another_is_the_same_codec(cid, kw):
    """The values ``params`` resolved itself do not count as asked for."""
    x = _field()
    eps, tau = _setup(x)
    first = get(cid, block=8, **kw)
    again = get(cid, **first.params)
    assert again.params == first.params
    assert again.encode(x, DOM, eps, tau=tau).to_bytes() == first.encode(x, DOM, eps, tau=tau).to_bytes()
