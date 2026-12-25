"""The certified conservative recovery: pointwise bound and region integrals on every decoder platform."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from field_helpers import smooth_field
from helpers import integral_errors, mesh_domain, power_law_field, region_weights

import teselado.certify as certify
from teselado.certify import CertifiedCodec, feasible, project, recovery_inputs, regions_for
from teselado.codecs import EscapeCoder, available, get
from teselado.codecs.base import Codec, register
from teselado.description import Description, DescriptionError, StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints

ROOT = Path(__file__).resolve().parents[2]


def _encode(x, domain, eps, tau, **kw):
    keys = ("base", "base_params", "beta", "anchor", "offsets", "regions", "block", "functionals", "target_prediction",
            "mechanism")
    params = {k: kw.pop(k) for k in keys if k in kw}
    codec = get("certified", **params)
    return codec, codec.encode(x, domain, eps, tau=tau, **kw)


def _head(desc):
    entry = next(e for e in desc.header["streams"] if e["name"] == "refine")
    return decode_ints(desc.stream("refine"), entry["count"])


def _levels(desc, n_regions):
    """The refinement mode of every region: 0 none, 1..3 marked values at that level, 4 stored exactly."""
    return _head(desc)[:n_regions]


def _refined_values(desc, n_regions):
    """(number of refined values, number of regions that refine values)."""
    counts = _head(desc)[n_regions:]
    return int(counts.sum()), int(counts.size)


def test_registered():
    assert "certified" in available() and "lsq-projection" in available() and "tightened-bound" in available()
    assert isinstance(get("certified"), CertifiedCodec)
    assert get("certified").params["target_prediction"] == "base"  # lorenzo decodes bit-exactly


@pytest.mark.parametrize("noise", [0.0, 0.3])
@pytest.mark.parametrize("eps_rel", [1e-2, 1e-3, 1e-4])
def test_bound_and_integrals_hold_under_decoder_perturbation(noise, eps_rel, rng):
    x = smooth_field((64, 64), rng, noise=noise)
    dom = Domain.grid(x.shape)
    eps = eps_rel * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, block=8, mechanism="projection")  # the box is the projection's
    desc = Description.from_bytes(desc.to_bytes())
    y = codec.decode(desc, dom)
    assert np.abs(y - x).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau  # every region, not a sample
    delta = desc.header["codec"]["params"]["delta"]
    b = desc.header["codec"]["params"]["beta"] * eps
    for trial in range(4):
        g = np.random.default_rng(trial)

        def perturb(stage, a, g=g, trial=trial):
            if stage == "v0":
                return a + g.uniform(-delta, delta, a.shape)
            if trial == 3:  # NaN-free but absurd multipliers of both signs
                return a + g.choice([-1.0, 1.0], a.shape) * 1e9
            return a + g.uniform(-10 * b, 10 * b, a.shape)

        yp = codec.decode(desc, dom, _perturb=perturb)
        assert np.abs(yp - x).max() <= eps, trial


def _domains():
    rng = np.random.default_rng(5)
    out = {}
    out["grid1d"] = (Domain.grid((200,)), smooth_field((200,), rng), 16, "cell-volume")
    g3 = Domain.grid((16, 16, 16), spacing=(0.5, 1.0, 2.0))
    out["grid3d"] = (g3, smooth_field((16, 16, 16), rng), 4, "cell-volume")
    lat, lon = np.linspace(-80, 80, 32), np.linspace(0, 357, 48)
    out["latlon"] = (Domain.latlon(lat, lon), smooth_field((32, 48), rng), 8, "cos-latitude")
    mesh = mesh_domain()
    out["mesh2d"] = (mesh, smooth_field((mesh.n_values,), rng), 4, "lumped-area")
    cloud = Domain.pointcloud(rng.uniform(0, 1, (400, 3)), rng.uniform(0.5, 2, 400))
    out["pointcloud"] = (cloud, smooth_field((400,), rng), 4, "given")
    out["pointcloud2d"] = (Domain.pointcloud(rng.uniform(0, 1, (300, 2))), smooth_field((300,), rng), 4, "given")
    return out


@pytest.mark.parametrize("name", list(_domains()))
def test_every_domain_kind(name):
    dom, x, block, weights_kind = _domains()[name]
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=block)
    assert R > 1 and (W > 0).all()
    tau = 0.01 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, block=block)
    desc = Description.from_bytes(desc.to_bytes())
    y = codec.decode(desc, dom)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert np.abs(y - x).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau
    cons = desc.header["conservation"]
    assert cons["weights"] == weights_kind and cons["n_regions"] == R and cons["tau"] == tau
    assert cons["regions"] == ("blocks" if dom.kind in ("grid", "latlon") else "leaves")


def test_float32_fields_round_to_the_source_dtype_inside_the_bound(rng):
    x = (smooth_field((48, 48), rng) + 300.0).astype("float32")
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, block=8)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert y.dtype == np.float32
    assert np.abs(y.astype(np.float64) - x.astype(np.float64)).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau


def test_refinement_makes_every_region_feasible(rng):
    x = smooth_field((64, 64), rng, noise=0.2)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.005 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, block=8, beta=0.01)
    levels = _levels(desc, R)
    assert levels.min() >= 0 and levels.max() <= 4
    assert (levels > 0).sum() > 0 and (levels == 0).sum() < R  # the base left regions infeasible and refinement acted
    inp = recovery_inputs(desc, dom)
    p = desc.header["codec"]["params"]
    ok = feasible(inp["v0"], inp["weights"], inp["labels"], R, inp["targets"], inp["box"], p["delta"])
    refined = levels < 4
    assert ok[refined].all()
    y = codec.decode(desc, dom)
    assert np.abs(y - x).max() <= eps and integral_errors(x, y, dom, lab, R).max() <= tau
    assert p["exact_regions"] == int((levels == 4).sum())


def test_exact_regions_when_no_level_can_reach_the_target(rng):
    x = smooth_field((32, 32), rng, noise=0.2)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.002 * eps * float(W.max())
    # the mean anchor would avoid the exact regions this test is about
    codec, desc = _encode(x, dom, eps, tau, block=8, beta=1e-4, anchor="none")
    levels = _levels(desc, R)
    assert (levels == 4).sum() == desc.header["codec"]["params"]["exact_regions"] > 0
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.abs(y - x).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau
    for k in np.flatnonzero(levels == 4):
        assert np.array_equal(y.reshape(-1)[lab == k], x.reshape(-1)[lab == k])


@register
class _WildBase(Codec):
    """A test base codec that stores the field raw and decodes with a violation (3 eps) on every 7th value and on the
    whole first 8 x 8 block of a 32-wide grid, so the verify-and-escape step stores those values exactly."""

    id = "test-wild-base"

    def _encode(self, x, domain, eps):
        return [StreamSpec("residual", "residual", "raw", x.size, x.astype("<f8").tobytes())]

    def _decode(self, streams, domain, eps, dtype, params):
        v = np.frombuffer(streams["residual"], dtype="<f8").copy()
        idx = np.arange(v.size)
        bad = (idx % 7 == 0) | ((idx // 32 < 8) & (idx % 32 < 8))
        v[bad] += 3.0 * eps
        return v.astype(dtype).reshape(domain.shape)


def test_escaped_values_keep_box_zero(rng):
    x = smooth_field((32, 32), rng, noise=0.05)
    dom = Domain.grid(x.shape)
    eps = 1e-2 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, base="test-wild-base", block=8)
    assert codec.params["target_prediction"] == "neighbors"
    esc, _ = EscapeCoder.decode(desc.stream("base.escapes"), np.float64)
    assert esc.size > 0
    inp = recovery_inputs(desc, dom)
    b = desc.header["codec"]["params"]["beta"] * eps
    box = inp["box"]
    assert np.all(box[esc] == 0.0)
    keep = np.setdiff1d(np.arange(x.size), esc)
    assert np.allclose(box[keep], b)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.array_equal(y.reshape(-1)[esc], x.reshape(-1)[esc])  # escaped values come back untouched
    assert np.abs(y - x).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau  # includes the region whose values all escaped
    assert _levels(desc, R)[0] == 0


def test_k3_moments_conserved(rng):
    x = smooth_field((32, 32), rng, noise=0.05)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.05 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, block=8, beta=0.1, functionals=3)
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.abs(y - x).max() <= eps
    assert integral_errors(x, y, dom, lab, R).max() <= tau
    pts = dom.points()
    xb = np.bincount(lab, weights=w * pts[:, 0], minlength=R) / W
    yb = np.bincount(lab, weights=w * pts[:, 1], minlength=R) / W
    dx, dy = pts[:, 0] - xb[lab], pts[:, 1] - yb[lab]
    L = np.sqrt(np.bincount(lab, weights=w * (dx**2 + dy**2), minlength=R) / W)  # the weighted radius of the region
    err = (y - x).reshape(-1)
    for d in (dx, dy):
        mom = np.abs(np.bincount(lab, weights=w * d * err, minlength=R))
        assert (mom <= tau * L).all(), (mom / (tau * L)).max()
    inp = recovery_inputs(desc, dom)
    assert inp["targets"].shape == (R, 3) and inp["expected_lambda"].shape == (R, 3)


def test_target_prediction_neighbors_on_lorenzo_round_trips(rng):
    x = smooth_field((40, 40), rng)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, block=8, target_prediction="neighbors")
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.abs(y - x).max() <= eps and integral_errors(x, y, dom, lab, R).max() <= tau


def test_given_regions_and_numbering_independence(rng):
    x = smooth_field((32, 32), rng)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab0, R, w, W = region_weights(dom, block=8)
    perm = rng.permutation(R)
    lab = perm[lab0]
    tau = 0.01 * eps * float(W.max())
    # under the offsets the regions are visited in label order, so only the projection ignores the numbering
    codec = get("certified", regions="given", mechanism="projection")
    desc = codec.encode(x, dom, eps, tau=tau, labels=lab)
    with pytest.raises(ValueError):
        codec.decode(desc, dom)  # the labels are not in the description
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom, labels=lab)
    assert desc.header["conservation"]["regions"] == "given"
    assert integral_errors(x, y, dom, lab, R).max() <= tau and np.abs(y - x).max() <= eps
    ref_codec, ref = _encode(x, dom, eps, tau, block=8, mechanism="projection")
    y0 = ref_codec.decode(ref, dom)
    assert np.allclose(y, y0, rtol=0, atol=1e-12 * eps)  # the regions are the same sets, only numbered differently
    with pytest.raises(ValueError):
        codec.encode(x, dom, eps, tau=tau, labels=lab + 1)  # not 0..R-1
    with pytest.raises(ValueError):
        codec.encode(x, dom, eps, tau=tau, labels=np.where(lab == 3, R + 2, lab))  # empty regions


def test_edge_region_layouts(rng):
    x = smooth_field((24, 24), rng, noise=0.05)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    for lab in (np.zeros(x.size, dtype=np.int64), np.arange(x.size)):  # one region; R = n
        w = dom.weights()
        R = int(lab.max()) + 1
        W = np.bincount(lab, weights=w, minlength=R)
        tau = 0.01 * eps * float(W.max())
        codec = get("certified", regions="given")
        desc = codec.encode(x, dom, eps, tau=tau, labels=lab)
        y = codec.decode(desc, dom, labels=lab)
        assert np.abs(y - x).max() <= eps and integral_errors(x, y, dom, lab, R).max() <= tau
    c = np.full((16, 16), 2.5)  # a constant field
    d2 = Domain.grid(c.shape)
    codec = get("certified", block=8)
    desc = codec.encode(c, d2, 0.01, tau=0.01 * 0.01 * 64)
    y = codec.decode(desc, d2)
    assert np.abs(y - c).max() <= 0.01


def _rate_ratio(beta="auto", mechanism="projection"):
    x = power_law_field(256, 3.0)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    tau = 0.01 * eps * 256
    cert = get("certified", beta=beta, block=16, mechanism=mechanism).encode(x, dom, eps, tau=tau)
    plain = get("lorenzo").encode(x, dom, eps)
    return cert.payload_bits / plain.payload_bits, cert, plain.payload_bits


@pytest.mark.parametrize("mechanism", ["auto", "projection"])
def test_rate_overhead_is_small(mechanism):
    ratio, cert, plain_bits = _rate_ratio(mechanism=mechanism)
    print(f"rate ratio certified({mechanism})/lorenzo = {ratio:.4f} ({cert.payload_bits} / {plain_bits} bits)")
    assert ratio < 1.05


def test_rate_overhead_is_recorded_and_bounded():
    for beta in (*certify.AUTO_BETAS, "auto"):
        ratio, cert, plain_bits = _rate_ratio(beta)
        n_vals, n_regs = _refined_values(cert, 256)
        used = cert.header["codec"]["params"]["beta"]
        print(f"beta {beta} (used {used}): ratio {ratio:.4f}, refined values {n_vals} in {n_regs} regions")
        assert ratio < 1.20


def test_marked_refinement_refines_values_not_regions(rng):
    x = smooth_field((64, 64), rng, noise=0.2)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.005 * eps * float(W.max())
    codec, desc = _encode(x, dom, eps, tau, block=8, beta=0.02)
    modes = _levels(desc, R)
    n_vals, n_regs = _refined_values(desc, R)
    assert 0 < n_regs and n_vals < int(((modes >= 1) & (modes <= 3)).sum()) * 64  # fewer than whole regions
    inp = recovery_inputs(desc, dom)
    p = desc.header["codec"]["params"]
    ok = feasible(inp["v0"], inp["weights"], inp["labels"], R, inp["targets"], inp["box"], p["delta"])
    assert ok[modes < 4].all()
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.abs(y - x).max() <= eps and integral_errors(x, y, dom, lab, R).max() <= tau


def test_refined_positions_round_trip(rng):
    x = smooth_field((64, 64), rng, noise=0.2)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    codec, desc = _encode(x, dom, eps, 0.005 * eps * float(W.max()), block=8, beta=0.02, offsets=1)
    desc = Description.from_bytes(desc.to_bytes())
    inp = recovery_inputs(desc, dom)
    base = get("lorenzo")
    v0b = base.decode(base.encode(x, dom, inp["eps_q"]), dom).reshape(-1)
    modes = _levels(desc, R)
    n_vals, _ = _refined_values(desc, R)
    changed = np.flatnonzero(inp["v0"] != v0b)
    exact = modes[lab] == 4
    marked = changed[~exact[changed]]
    assert 0 < marked.size <= n_vals  # a refined value whose code is 0 may stay equal
    assert (modes[lab[marked]] >= 1).all()
    assert np.abs(inp["v0"][marked] - x.reshape(-1)[marked]).max() <= inp["eps_q"] / 4 * (1 + 1e-12)
    # the decoder rebuilds the same v0 from the container as the encoder simulated
    assert np.array_equal(inp["v0"], recovery_inputs(Description.from_bytes(desc.to_bytes()), dom)["v0"])


def test_beta_auto_chooses_the_fewest_bits_and_decodes(rng):
    x = smooth_field((64, 64), rng, noise=0.1)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    tau = 0.01 * eps * float(W.max())
    bits = {b: get("certified", beta=b, block=8).encode(x, dom, eps, tau=tau).payload_bits for b in certify.AUTO_BETAS}
    codec, desc = _encode(x, dom, eps, tau, block=8, mechanism="projection")
    assert codec.params["beta"] == "auto"
    assert desc.payload_bits == min(bits.values())
    assert bits[desc.header["codec"]["params"]["beta"]] == min(bits.values())
    y = codec.decode(Description.from_bytes(desc.to_bytes()), dom)
    assert np.abs(y - x).max() <= eps and integral_errors(x, y, dom, lab, R).max() <= tau


def test_header_validates_against_the_schema(rng):
    jsonschema = pytest.importorskip("jsonschema")
    x = smooth_field((32, 32), rng)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    codec, desc = _encode(x, dom, eps, 0.01 * eps * 64, block=8, offsets=1)
    jsonschema.Draft202012Validator(Description.header_schema()).validate(desc.header)
    Description.check_header(desc.header)
    h = desc.header
    assert h["codec"]["id"] == "certified"
    p = h["codec"]["params"]
    for key in ("base", "base_params", "beta", "regions", "block", "functionals", "target_prediction"):
        assert key in p
    assert "delta" in p and "exact_regions" in p
    names = [s["name"] for s in h["streams"]]
    assert names == ["base.residual", "base.escapes", "targets", "refine", "refine.positions", "refine.residual"]
    roles = {s["name"]: (s["role"], s["coder"]) for s in h["streams"]}
    assert roles["base.escapes"] == ("escapes", "raw") and roles["base.residual"] == ("residual", "ans-static")
    assert roles["targets"] == ("side", "ans-static") and roles["refine"] == ("side", "ans-static")
    assert roles["refine.positions"] == ("side", "ans-static")
    assert roles["refine.residual"] == ("residual", "ans-static")
    assert p["beta"] in certify.AUTO_BETAS
    assert set(h["conservation"]) == {"tau", "regions", "n_regions", "weights"}
    again = Description.from_bytes(desc.to_bytes())
    assert again.header == desc.header


def test_recovery_inputs_reproduce_the_decode(rng):
    x = smooth_field((48, 48), rng, noise=0.1)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())
    lab, R, w, W = region_weights(dom, block=8)
    codec, desc = _encode(x, dom, eps, 0.01 * eps * float(W.max()), block=8, mechanism="projection")
    desc = Description.from_bytes(desc.to_bytes())
    y = codec.decode(desc, dom)
    inp = recovery_inputs(desc, dom)
    for key in ("v0", "box", "weights", "targets", "expected_v", "expected_lambda"):
        assert inp[key].dtype == np.float64, key
    assert inp["labels"].dtype == np.int32 and isinstance(inp["iterations"], int)
    v, lam, _ = project(inp["v0"], inp["weights"], inp["labels"].astype(np.int64), R, inp["targets"], inp["box"])
    assert np.abs(v - y.reshape(-1)).max() <= 1e-12 * eps
    assert np.abs(v - inp["expected_v"]).max() <= 1e-12 * eps
    assert np.allclose(lam, inp["expected_lambda"], rtol=0, atol=1e-12 * eps)


def _encode_hash(env_hashseed, threads):
    code = textwrap.dedent(
        """
        import hashlib, numpy as np
        from teselado.domain import Domain
        from teselado.codecs import get
        rng = np.random.default_rng(3)
        x = np.cumsum(np.cumsum(rng.standard_normal((48, 48)), 0), 1) / 40.0
        d = Domain.grid(x.shape)
        c = get("certified", block=8)
        desc = c.encode(x, d, 1e-3, tau=0.01 * 1e-3 * 64)
        y = c.decode(desc, d)
        print(hashlib.sha256(desc.to_bytes() + y.tobytes()).hexdigest())
        """
    )
    env = dict(os.environ, PYTHONHASHSEED=str(env_hashseed), OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True, cwd=ROOT)
    return out.stdout.strip()


def test_determinism_across_runs_hash_seeds_and_thread_counts(rng):
    x = smooth_field((32, 32), rng)
    dom = Domain.grid(x.shape)
    a = get("certified", block=8).encode(x, dom, 1e-3, tau=0.01 * 1e-3 * 64).to_bytes()
    b = get("certified", block=8).encode(x, dom, 1e-3, tau=0.01 * 1e-3 * 64).to_bytes()
    assert a == b
    assert _encode_hash(0, 1) == _encode_hash(1, 4)


def test_adversarial_verification_catches_a_planted_bug(monkeypatch, rng):
    x = smooth_field((32, 32), rng)
    dom = Domain.grid(x.shape)
    eps = 1e-3 * float(x.max() - x.min())

    def no_clip_wrong_root(v0, w, labels, n_regions, targets, box, functionals=1, coords=None, _perturb=None):
        # a projection without the clip that shifts every value by a multiplier that is not the root
        return v0 + 2.0 * eps, np.zeros((n_regions, functionals)), 1

    monkeypatch.setattr(certify, "project", no_clip_wrong_root)
    with pytest.raises(RuntimeError, match="region|value"):
        get("certified", block=8, mechanism="projection").encode(x, dom, eps, tau=0.01 * eps * 64)


def test_invalid_parameters_and_corruption(rng):
    x = smooth_field((32, 32), rng)
    dom = Domain.grid(x.shape)
    eps = 1e-3
    with pytest.raises(ValueError, match="tau"):
        get("certified", block=8).encode(x, dom, eps)  # tau is required
    with pytest.raises(ValueError, match="tau"):
        get("certified", block=8).encode(x, dom, eps, tau=1e-12)  # not above the decoder tolerance times W
    with pytest.raises(ValueError, match="eps"):
        get("certified", block=8, beta=0.999).encode(x, dom, eps, tau=0.5, delta=0.01)
    with pytest.raises(ValueError):
        get("certified", beta=0.0)
    with pytest.raises(ValueError):
        get("certified", functionals=2)
    with pytest.raises(ValueError):
        get("certified", target_prediction="nope")
    with pytest.raises(KeyError, match="lorenzo"):
        get("certified", base="nope")
    with pytest.raises(ValueError):
        get("certified", functionals=3).encode(np.zeros(100), Domain.grid((100,)), 0.1, tau=1.0)  # K = 3 needs 2 axes
    codec, desc = _encode(x, dom, eps, 0.01 * eps * 64, block=8)
    raw = bytearray(desc.to_bytes())
    raw[-3] ^= 0xFF
    with pytest.raises(DescriptionError, match="crc32|check"):
        Description.from_bytes(bytes(raw))
    with pytest.raises(DescriptionError, match="domain"):
        codec.decode(desc, Domain.grid((32, 33)).__class__.grid((32, 32), spacing=(2.0, 1.0)))


def test_regions_for():
    lab, R = regions_for(Domain.grid((20, 33)), "blocks", 8)
    assert R == 3 * 5 and lab.shape == (660,) and lab[0] == 0 and lab.max() == R - 1
    lab3, R3 = regions_for(Domain.grid((8, 8, 8)), "blocks", 4)
    assert R3 == 8 and np.bincount(lab3).tolist() == [64] * 8
    mesh = mesh_domain()
    labm, Rm = regions_for(mesh, "blocks", 4)
    assert Rm == len(np.unique(labm)) and np.bincount(labm).max() <= 16
    with pytest.raises(ValueError):
        regions_for(Domain.grid((4, 4)), "given")
    with pytest.raises(ValueError):
        regions_for(Domain.grid((4, 4)), "nope")
