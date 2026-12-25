"""The certified projection on torch (CPU and CUDA) beside the numpy reference, selectable at decode."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "certify"))

from helpers import integral_errors, mesh_domain, region_weights  # noqa: E402
from learned_cases import field_on  # noqa: E402

from teselado.certify import project, recovery_inputs  # noqa: E402
from teselado.codecs import get  # noqa: E402
from teselado.description import Description  # noqa: E402
from teselado.domain import Domain  # noqa: E402


def smooth_field(shape, rng, noise=0.01, dtype="float64"):
    """A smooth multi-scale field plus white noise (the builder of tests/field_helpers.py)."""
    grids = np.meshgrid(*[np.linspace(0.0, 1.0, n) for n in shape], indexing="ij")
    f = np.zeros(shape)
    for k, g in enumerate(grids):
        f += np.sin(2.0 * np.pi * (k + 1.5) * g) + 0.5 * np.cos(7.0 * g + k)
    f += noise * rng.standard_normal(shape)
    return f.astype(dtype)


CUDA_NEEDS_MB = 600  # the tests are tiny; the GPU is shared, so they skip when little memory is free


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    free, _ = torch.cuda.mem_get_info()
    if free < CUDA_NEEDS_MB * 2**20:
        pytest.skip(f"only {free / 2**20:.0f} MB of CUDA memory free (the GPU is shared)")
    return "cuda"


DEVICES = ["cpu", pytest.param("cuda", id="cuda")]


def _device(name):
    return _cuda() if name == "cuda" else "cpu"


def project_torch(*a, **k):
    from teselado.learned.project import project_torch as fn

    return fn(*a, **k)


# one description per case: dtype, functionals, regions
CASES = [
    ("float64", 1, "blocks"),
    ("float32", 1, "blocks"),
    ("float64", 3, "blocks"),
    ("float32", 3, "blocks"),
    ("float64", 1, "given"),
    ("float32", 3, "given"),
]


def _given_labels(shape, block=8):
    idx = np.indices(shape)
    lab = (idx[0] // block) * ((shape[1] + block - 1) // block) + idx[1] // block
    rng = np.random.default_rng(5)
    perm = rng.permutation(int(lab.max()) + 1)  # a numbering that is not row-major, so the labels are really given
    return perm[lab].reshape(-1).astype(np.int64)


def _certified(dtype, k_func, regions, seed=0):
    rng = np.random.default_rng(100 + seed)
    x = smooth_field((32, 32), rng, noise=0.05, dtype=dtype)
    dom = Domain.grid(x.shape)
    eps = 2e-3 * float(x.max() - x.min())
    tau = 0.4 * eps
    labels = _given_labels(x.shape) if regions == "given" else None
    codec = get("certified", regions=regions, block=8, functionals=k_func, base="lorenzo", mechanism="projection")
    desc = Description.from_bytes(codec.encode(x, dom, eps, tau=tau, labels=labels).to_bytes())
    return codec, desc, dom, x, eps, tau, labels


@pytest.mark.parametrize("dtype,k_func,regions", CASES)
def test_torch_cpu_matches_numpy(dtype, k_func, regions):
    codec, desc, dom, x, eps, tau, labels = _certified(dtype, k_func, regions)
    inp = recovery_inputs(desc, dom, labels=labels)
    rng_v = float(np.ptp(x.astype(np.float64)))
    n_regions = inp["targets"].shape[0]
    coords = inp.get("coords")
    v, lam, it = project_torch(
        inp["v0"], inp["weights"], inp["labels"], n_regions, inp["targets"], inp["box"], k_func, coords, device="cpu"
    )
    assert v.dtype == np.float64 and lam.dtype == np.float64 and lam.shape == (n_regions, k_func)
    assert float(np.abs(v - inp["expected_v"]).max()) <= 1e-12 * rng_v
    assert float(np.abs(lam - inp["expected_lambda"]).max()) <= 1e-12 * rng_v
    assert it == inp["iterations"] or k_func == 3 and abs(it - inp["iterations"]) <= 1


def _problem(rng, n=900, R=20, k_func=1, saturate=True, zero_frac=0.2):
    labels = rng.integers(0, R, n)
    labels[:R] = np.arange(R)
    labels = np.sort(labels) if k_func == 3 else labels
    w = rng.uniform(0.5, 2.0, n)
    box = np.where(rng.random(n) < zero_frac, 0.0, rng.uniform(0.01, 0.1, n))
    v0 = rng.normal(size=n)
    coords = rng.uniform(0, 10, (n, 2))
    if k_func == 3:
        # reachable targets (a feasible shift of the box): where the target is out of reach the multiplier of the
        # three-functional problem diverges and only the bound is a contract, which the decode tests cover
        wk = np.bincount(labels, weights=w, minlength=R)
        xb = np.bincount(labels, weights=w * coords[:, 0], minlength=R) / wk
        yb = np.bincount(labels, weights=w * coords[:, 1], minlength=R) / wk
        phi = np.stack([np.ones(n), coords[:, 0] - xb[labels], coords[:, 1] - yb[labels]], axis=1)
        dv = box * np.sin(coords[:, 0]) * 0.5
        targets = np.stack([np.bincount(labels, weights=w * phi[:, j] * (v0 + dv), minlength=R) for j in range(3)], 1)
        return v0, w, labels, R, targets, box, coords
    cap = np.bincount(labels, weights=w * box, minlength=R)
    base = np.bincount(labels, weights=w * v0, minlength=R)
    r = rng.uniform(-0.8, 0.8, R) * cap
    if saturate:
        r[::4] = 3.0 * cap[::4] + 1.0  # out of reach: saturates at the box edge
    targets = (base + r)[:, None]
    return v0, w, labels, R, targets, box, coords


@pytest.mark.parametrize("k_func", [1, 3])
def test_torch_cpu_matches_numpy_on_saturated_and_zero_box_problems(k_func):
    rng = np.random.default_rng(3)
    v0, w, labels, R, targets, box, coords = _problem(rng, k_func=k_func)
    ref = project(v0, w, labels, R, targets, box, k_func, coords)
    got = project_torch(v0, w, labels, R, targets, box, k_func, coords, device="cpu")
    assert np.abs(got[0] - ref[0]).max() <= 1e-12 * np.ptp(v0)
    assert np.abs(got[1] - ref[1]).max() <= 1e-12 * np.ptp(v0)
    assert np.all(np.abs(got[0] - v0) <= box + 1e-15)


def test_edge_regions_single_value_empty_and_one_region():
    # a region with no values (label 2 never occurs), single-value regions, all zero boxes in one region
    labels = np.array([0, 1, 1, 3, 4, 4, 4], dtype=np.int64)
    w = np.array([1.0, 2.0, 1.0, 3.0, 1.0, 1.0, 1.0])
    v0 = np.array([0.5, 1.0, -1.0, 2.0, 0.0, 0.1, 0.2])
    box = np.array([0.1, 0.2, 0.2, 0.3, 0.0, 0.0, 0.0])
    targets = (np.bincount(labels, weights=w * v0, minlength=5) + np.array([0.05, 0.1, 0.0, -0.9, 0.0]))[:, None]
    ref = project(v0, w, labels, 5, targets, box)
    got = project_torch(v0, w, labels, 5, targets, box, device="cpu")
    assert np.allclose(got[0], ref[0], rtol=0, atol=1e-13) and np.allclose(got[1], ref[1], rtol=0, atol=1e-13)
    assert got[1][2, 0] == 0.0  # the empty region has lambda 0
    # one region holding every value
    n = 60
    v0 = np.linspace(-1, 1, n)
    w = np.ones(n)
    box = np.full(n, 0.05)
    targets = np.array([[v0.sum() + 0.7]])
    ref = project(v0, w, np.zeros(n, dtype=np.int64), 1, targets, box)
    got = project_torch(v0, w, np.zeros(n, dtype=np.int64), 1, targets, box, device="cpu")
    assert np.allclose(got[0], ref[0], rtol=0, atol=1e-13)
    # one value
    got = project_torch(np.array([2.0]), np.array([1.5]), np.array([0]), 1, np.array([[3.01]]), np.array([0.1]))
    assert np.isclose(got[0][0], 2.0 + 0.01 / 1.5, atol=1e-14)


@pytest.mark.parametrize("dtype,k_func,regions", CASES)
def test_torch_cuda_matches_numpy_within_delta(dtype, k_func, regions):
    dev = _cuda()
    codec, desc, dom, x, eps, tau, labels = _certified(dtype, k_func, regions)
    inp = recovery_inputs(desc, dom, labels=labels)
    n_regions = inp["targets"].shape[0]
    v, lam, _ = project_torch(
        inp["v0"], inp["weights"], inp["labels"], n_regions, inp["targets"], inp["box"], k_func, inp.get("coords"),
        device=dev,
    )
    assert float(np.abs(v - inp["expected_v"]).max()) <= inp["delta"]
    assert float(np.abs(lam - inp["expected_lambda"]).max()) <= inp["delta"]
    # the bound holds whatever the platform computed
    assert float(np.abs(v - inp["v0"]).max()) <= float(inp["box"].max()) + 1e-15


@pytest.mark.parametrize("dev_name", DEVICES)
@pytest.mark.parametrize("dtype,k_func,regions", CASES)
def test_decode_backend_torch_keeps_bound_and_integrals(dtype, k_func, regions, dev_name):
    dev = _device(dev_name)
    codec, desc, dom, x, eps, tau, labels = _certified(dtype, k_func, regions)
    y0 = codec.decode(desc, dom, labels=labels)
    y = codec.decode(desc, dom, labels=labels, backend="torch", device=dev)
    assert y.dtype == y0.dtype and y.shape == y0.shape
    assert float(np.abs(y.astype(np.float64) - x.astype(np.float64)).max()) <= eps
    lab, R, w, _ = region_weights(dom, block=8, labels=labels) if regions == "blocks" else (labels, None, None, None)
    if regions == "given":
        R = int(labels.max()) + 1
    errs = integral_errors(x, y, dom, lab, R)
    assert float(errs.max()) <= tau
    if k_func == 3:
        pts = dom.points()
        wk = dom.weights()
        xb = np.bincount(lab, weights=wk * pts[:, 0], minlength=R) / np.bincount(lab, weights=wk, minlength=R)
        d = (y.astype(np.float64) - x.astype(np.float64)).reshape(-1)
        mom = np.abs(np.bincount(lab, weights=wk * (pts[:, 0] - xb[lab]) * d, minlength=R))
        assert float(mom.max()) <= tau * float(np.abs(pts[:, 0] - xb[lab]).max()) * 2 + 1e-12
    # CPU decode of the same description differs only by the platform's rounding of the projection
    gap = float(np.abs(y.astype(np.float64) - y0.astype(np.float64)).max())
    assert gap <= (1e-9 if dev_name == "cpu" else desc.header["codec"]["params"]["delta"] + 1e-7 * float(np.ptp(x)))


def test_decode_backend_torch_on_a_mesh_domain():
    dom = mesh_domain(17)
    x = field_on(dom, seed=2, dtype="float64")
    eps = 1e-3 * float(np.ptp(x))
    tau = 0.4 * eps
    codec = get("certified", base="lorenzo")
    try:
        desc = Description.from_bytes(codec.encode(x, dom, eps, tau=tau).to_bytes())
    except Exception as exc:  # the lorenzo base needs a grid; a mesh base is not part of this unit
        pytest.skip(f"base codec does not take a mesh: {exc}")
    y = codec.decode(desc, dom, backend="torch")
    assert float(np.abs(y - x).max()) <= eps


@pytest.mark.parametrize("dev_name", DEVICES)
def test_tesela_decodes_with_both_backends(dev_name):
    from teselado.learned.tessellation import TeselaCodec, TessellationCodec

    dev = _device(dev_name)
    tiny = {"width": 32, "siren_width": 16, "p_max": 16, "p_min": 4, "l_max": 128, "l_min": 16}
    base = TessellationCodec(**tiny).init_untrained(seed=0)
    codec = TeselaCodec.with_base(base, anchor="means", beta=0.05)
    dom = Domain.grid((64, 64))
    x = field_on(dom, seed=4, stress=True)
    eps = 0.02 * float(np.ptp(x))
    tau = 0.5 * eps
    desc = Description.from_bytes(codec.encode(x, dom, eps, tau=tau).to_bytes())
    y0 = codec.decode(desc, dom)
    y1 = codec.decode(desc, dom, backend="torch", device=dev)
    assert float(np.abs(y1.astype(np.float64) - x.astype(np.float64)).max()) <= eps
    lab, R, _, _ = region_weights(dom, block=16)
    assert float(integral_errors(x, y1, dom, lab, R).max()) <= tau
    delta = desc.header["codec"]["params"]["delta"]
    assert float(np.abs(y1.astype(np.float64) - y0.astype(np.float64)).max()) <= delta + 1e-9


def test_unknown_backend_and_missing_extra_refused():
    codec, desc, dom, *_ = _certified("float64", 1, "blocks")
    with pytest.raises(ValueError, match="backend"):
        codec.decode(desc, dom, backend="jax")
    with pytest.raises(ValueError, match="device"):
        codec.decode(desc, dom, backend="torch", device="tpu")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            codec.decode(desc, dom, backend="torch", device="cuda")
    # without the extra: torch unimportable in a fresh interpreter, the error names the install hint
    code = textwrap.dedent(
        """
        import sys
        sys.modules["torch"] = None
        import numpy as np
        from teselado.codecs import get
        from teselado.description import Description
        from teselado.domain import Domain
        x = np.add.outer(np.linspace(0, 1, 16), np.linspace(0, 1, 16)) ** 2
        dom = Domain.grid(x.shape)
        c = get("certified", block=8)
        d = Description.from_bytes(c.encode(x, dom, 1e-3, tau=1e-4).to_bytes())
        try:
            c.decode(d, dom, backend="torch")
        except ValueError as exc:
            assert 'pip install "teselado[learned]"' in str(exc), str(exc)
            print("ok")
        else:
            raise SystemExit("decode with backend torch worked without torch")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.stdout, r.stderr)


def test_core_imports_without_torch_after_change():
    """The projection port is imported lazily: the core, the codecs and certify never load torch, and the numpy
    decode works with torch unimportable."""
    code = textwrap.dedent(
        """
        import sys
        sys.modules["torch"] = None
        import numpy as np
        import teselado, teselado.codecs, teselado.certify
        assert "torch" not in {m.split(".")[0] for m in sys.modules if sys.modules[m] is not None}
        assert "teselado.learned.project" not in sys.modules
        from teselado.codecs import get
        from teselado.description import Description
        from teselado.domain import Domain
        x = np.add.outer(np.linspace(0, 1, 16), np.linspace(0, 1, 16)) ** 2
        dom = Domain.grid(x.shape)
        c = get("certified", block=8)
        d = Description.from_bytes(c.encode(x, dom, 1e-3, tau=1e-4).to_bytes())
        c.decode(d, dom)
        assert "teselado.learned.project" not in sys.modules
        print("ok")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.stdout, r.stderr)


@pytest.mark.parametrize("dev_name", DEVICES)
@pytest.mark.parametrize("k_func", [1, 3])
def test_torch_decode_deterministic(k_func, dev_name):
    dev = _device(dev_name)
    codec, desc, dom, *_rest, labels = _certified("float32", k_func, "blocks")
    a = codec.decode(desc, dom, labels=labels, backend="torch", device=dev)
    b = codec.decode(desc, dom, labels=labels, backend="torch", device=dev)
    assert np.array_equal(a, b)
