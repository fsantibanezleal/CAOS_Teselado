"""A learned description decodes to the same field on another processor (issue 53).

The decoder half of every network runs in float64 (``decoder_precision="double"``, the default); a description without
that key was written in float32 (``"single"``) and is read so. The first part checks the reading rule through every
public entry, the second that no layer of the float64 copy sees float32, the third compares decodes of a second process
with other instruction sets (this file run as a script) and pinned descriptions written on Windows, and the last the
``device`` of a learned base.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))

import pinned_cases as P  # noqa: E402

import teselado.learned  # noqa: E402,F401  (registers the codecs)
from teselado.certify import CertifiedCodec, recovery_inputs  # noqa: E402
from teselado.codecs import get  # noqa: E402
from teselado.description import Description, DescriptionError, seal  # noqa: E402
from teselado.domain import Domain  # noqa: E402
from teselado.learned.base import LearnedCodec  # noqa: E402
from teselado.learned.tessellation import TeselaCodec  # noqa: E402
from teselado.residual_coding import LEARNED_IDS, header_params, read_params  # noqa: E402

LEARNED = ("vqvae", "fsq", "rfsq", "ae-predictor", "set-field", "tessellation")
# an untrained tessellation stores no quantizer, so no network would run in a decode: every leaf takes two
TINY = {**P.TINY, "ae-predictor": {"width": 16},
        "tessellation": {**P.TINY["tessellation"], "adapt_levels": False, "fixed_levels": 2}}
ALTERNATE = {"ATEN_CPU_CAPABILITY": "default", "ONEDNN_MAX_CPU_ISA": "SSE41"}
EPS_REL = {"ae-predictor": 0.2}  # a loose bound, so that the autoencoder blocks are chosen


def domain_of(kind: str) -> Domain:
    return {"grid": Domain.grid((48, 64)), "square": Domain.grid((64, 64)), "mesh": P.mesh()}[kind]


def field_of(domain: Domain, dtype: str = "float32") -> np.ndarray:
    return P.field_of(domain).astype(dtype)


def span(x: np.ndarray) -> float:
    return float(x.max() - x.min())


def bound(cid: str, x: np.ndarray) -> float:
    return EPS_REL.get(cid, 1e-2) * span(x)


def make(cid: str, kind: str = "grid", state: Path | None = None, **params):
    domain = domain_of(kind)
    codec = get(cid, **{**TINY[cid], **params})
    if state is not None and Path(state).exists():
        codec.load_state(state)
    elif cid == "vqvae":
        codec.fit([P.field(domain.shape, seed=s) for s in range(1, 5)], domain, steps=4, batch=2, warmup=1,
                  eval_every=4, seed=0)
    elif cid == "ae-predictor":  # untrained it loses to the block Lorenzo predictor everywhere: no network in a decode
        codec.fit([P.field((64, 64), seed=s) for s in range(1, 9)], Domain.grid((64, 64)), steps=220, batch=16,
                  lr=3e-3, warmup=50, seed=0, eval_every=250)
    else:
        codec.init_untrained(-2.0, 2.0, seed=5)
    return codec


@pytest.fixture(scope="module")
def states(tmp_path_factory):
    """(codec id) -> state file, fitted or initialised once."""
    root = tmp_path_factory.mktemp("states")
    made: dict[str, Path] = {}

    def state_of(cid: str) -> Path:
        if cid not in made:
            made[cid] = root / f"{cid}.state"
            make(cid).save_state(made[cid])
        return made[cid]

    return state_of


def kind_of(cid: str) -> str:
    return "square" if cid == "ae-predictor" else "grid"


@contextlib.contextmanager
def layer_dtypes():
    """The floating dtypes of the inputs of every network layer run inside the block."""
    seen: set = set()

    def hook(module, args, output):
        if next(module.parameters(recurse=False), None) is not None:
            seen.update(a.dtype for a in args if torch.is_tensor(a) and a.is_floating_point())

    handle = torch.nn.modules.module.register_module_forward_hook(hook)
    try:
        yield seen
    finally:
        handle.remove()


DTYPE = {"single": torch.float32, "double": torch.float64}


def reseal(desc: Description, change) -> Description:
    head = json.loads(json.dumps(desc.header))
    change(head["codec"]["params"])
    return Description(seal(head), desc.streams)


# the parameter ---------------------------------------------------------------------------------------------------
def test_the_learned_ids_are_the_learned_codecs():
    found = set()
    stack = [LearnedCodec]
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if isinstance(cls.__dict__.get("id"), str):
            found.add(cls.id)
    assert found == set(LEARNED_IDS) == set(LEARNED)


@pytest.mark.parametrize("cid", LEARNED)
def test_the_parameter(cid):
    codec = get(cid, **TINY[cid])
    assert codec.params["decoder_precision"] == "double"
    assert "decoder_precision" not in codec.arch_params()
    assert codec.variant(decoder_precision="single").params["decoder_precision"] == "single"
    assert "decoder_precision" not in header_params(codec.variant(decoder_precision="single").params)
    assert header_params(codec.params)["decoder_precision"] == "double"
    with pytest.raises(ValueError, match="decoder_precision"):
        get(cid, decoder_precision="half")


@pytest.mark.parametrize("cid", LEARNED)
def test_one_state_loads_into_both_precisions(cid, states):
    a, b = (make(cid, kind_of(cid), states(cid), decoder_precision=p) for p in ("single", "double"))
    assert a.state_sha256 == b.state_sha256


def test_the_reading_rule():
    assert read_params("rfsq", {"width": 8}) == {"width": 8, "decoder_precision": "single"}
    assert read_params("lorenzo", {}) == {}
    assert read_params("rfsq", {"decoder_precision": "double"})["decoder_precision"] == "double"
    wrapped = read_params("certified", {"base": "fsq", "base_params": {"width": 8}})
    assert wrapped["base_params"]["decoder_precision"] == "single"
    assert "decoder_precision" not in wrapped
    assert header_params({"base": "fsq", "base_params": wrapped["base_params"]})["base_params"] == {"width": 8}


def _entries(codec, desc, domain):
    """name -> call of every public entry of a learned codec that runs the decoder network."""
    out = {"decode": lambda: codec.decode(desc, domain)}
    if codec.residual_grid:
        out["residual_parts"] = lambda: codec.residual_parts(desc, domain)
    if desc.header["prefixes"]:
        out["decode_prefix"] = lambda: codec.decode_prefix(desc, domain, 0)
    if codec.id == "rfsq":
        out["decode_prefix_streams"] = lambda: codec.decode_prefix_streams(desc, domain, 1)
    return out


@pytest.mark.parametrize("written,reader", [("single", "double"), ("double", "single")])
@pytest.mark.parametrize("cid", LEARNED)
def test_the_header_decides_the_precision_of_every_entry(cid, written, reader, states):
    kind = kind_of(cid)
    domain = domain_of(kind)
    x = field_of(domain)
    eps = bound(cid, x)
    desc = make(cid, kind, states(cid), decoder_precision=written).encode(x, domain, eps)
    assert desc.header["codec"]["params"].get("decoder_precision") == (None if written == "single" else "double")
    codec = make(cid, kind, states(cid), decoder_precision=reader)
    for name, call in _entries(codec, desc, domain).items():
        with layer_dtypes() as seen:
            call()
        assert seen == {DTYPE[written]}, name
    assert np.abs(codec.decode(desc, domain).astype(np.float64) - x).max() <= eps


@pytest.mark.parametrize("cid", ("fsq", "rfsq", "tessellation"))
def test_another_value_of_the_key_is_a_description_error(cid, states):
    domain = domain_of("grid")
    codec = make(cid, "grid", states(cid))
    x = field_of(domain)
    bad = reseal(codec.encode(x, domain, bound(cid, x)), lambda p: p.update(decoder_precision="half"))
    for name, call in _entries(codec, bad, domain).items():
        with pytest.raises(DescriptionError, match="decoder_precision"):
            call()
            pytest.fail(name)


WRAPPERS = {
    "certified-offsets": ("certified", "rfsq", {"block": 8}),
    "certified-projection": ("certified", "set-field", {"block": 8, "beta": 0.05, "anchor": "none"}),
    "lsq-projection": ("lsq-projection", "fsq", {"block": 8}),
    "tightened-bound": ("tightened-bound", "fsq", {"block": 8}),
    "restore": ("restore", "fsq", {"block": 8}),
    "offset-grid": ("offset-grid", "rfsq", {"block": 8}),
    "tesela": ("tesela", "tessellation", {"block": 8, "beta": 0.05}),
}


def wrap(cid: str, base, params: dict):
    if cid == "tesela":
        return TeselaCodec.with_base(base, **params)
    if cid == "certified":
        return CertifiedCodec.with_base(base, **params)
    return type(get(cid)).with_base(base, **params)


def wrapper_of(name: str, states, precision: str):
    cid, base_id, params = WRAPPERS[name]
    return wrap(cid, make(base_id, "grid", states(base_id), decoder_precision=precision), params)


def encode_wrapped(codec, domain):
    x = field_of(domain)
    eps = 1e-2 * span(x)
    return x, eps, codec.encode(x, domain, eps, tau=eps * 8)


@pytest.mark.parametrize("written,reader", [("single", "double"), ("double", "single")])
@pytest.mark.parametrize("name", list(WRAPPERS))
def test_the_header_decides_the_precision_of_a_wrapped_base(name, written, reader, states):
    domain = domain_of("grid")
    x, eps, desc = encode_wrapped(wrapper_of(name, states, written), domain)
    recorded = desc.header["codec"]["params"]["base_params"].get("decoder_precision")
    assert recorded == (None if written == "single" else "double")
    codec = wrapper_of(name, states, reader)
    entries = {"decode": lambda: codec.decode(desc, domain)}
    if isinstance(codec, CertifiedCodec):
        entries["recovery_inputs"] = lambda: recovery_inputs(desc, domain, codec=codec)
        if desc.header["prefixes"]:
            entries["decode_prefix"] = lambda: codec.decode_prefix(desc, domain, 0)
    for entry, call in entries.items():
        with layer_dtypes() as seen:
            call()
        assert seen == {DTYPE[written]}, entry
    if name != "lsq-projection":  # it holds the integrals and no pointwise bound
        assert np.abs(codec.decode(desc, domain).astype(np.float64) - x).max() <= eps


def test_tesela_by_id_and_load_state_reads_the_header(states, tmp_path):
    domain = domain_of("grid")
    x, eps, desc = encode_wrapped(wrapper_of("tesela", states, "single"), domain)
    codec = get("tesela", block=8, beta=0.05, base_params=TINY["tessellation"])
    codec.load_state(states("tessellation"))
    with layer_dtypes() as seen:
        codec.decode(desc, domain)
    assert seen == {torch.float32}


# the float64 copy ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", LEARNED)
def test_no_layer_of_the_copy_sees_float32(cid, states):
    kind = kind_of(cid)
    domain = domain_of(kind)
    x = field_of(domain)
    codec = make(cid, kind, states(cid))
    desc = codec.encode(x, domain, bound(cid, x))
    copy = codec._decoder(codec.params)
    assert copy is not codec._module and next(codec._module.parameters()).dtype == torch.float32
    assert codec.variant(decoder_precision="double")._decoder(codec.params) is copy
    ran: list = []

    def check(module, args, output):
        if next(module.parameters(recurse=False), None) is None:
            return  # a container or an identity passes the dequantized codes (exact in float32) on to a layer
        out = output if torch.is_tensor(output) else None
        for t in [*args, out]:
            if torch.is_tensor(t) and t.is_floating_point():
                ran.append(t.dtype)

    handles = [m.register_forward_hook(check) for m in copy.modules()]
    try:
        for name, call in _entries(codec, desc, domain).items():
            call()
    finally:
        for h in handles:
            h.remove()
    assert ran and set(ran) == {torch.float64}
    codec.load_state(states(cid))
    assert codec._decoder(codec.params) is not copy


def test_a_float64_field_is_within_its_bound_in_double(states):
    domain = domain_of("grid")
    x = field_of(domain, "float64")
    codec = make("set-field", "grid", states("set-field"))
    eps = 1e-6 * span(x)
    desc = codec.encode(x, domain, eps)
    assert np.abs(codec.decode(desc, domain) - x).max() <= eps


# another processor -----------------------------------------------------------------------------------------------
def build(entry: dict):
    base = make(entry["base"], entry["domain"], Path(entry["state"]))
    return base if entry["wrapper"] is None else wrap(entry["wrapper"], base, entry["params"])


def decodes(entry: dict) -> dict[str, np.ndarray]:
    codec, domain = build(entry), domain_of(entry["domain"])
    desc = Description.from_bytes(Path(entry["tsd"]).read_bytes())
    out = {"decode": codec.decode(desc, domain)}
    for p in desc.header["prefixes"]:
        out[f"prefix{p['level']}"] = codec.decode_prefix(desc, domain, p["level"])
    return out


CASES = (
    [(cid, None, kind_of(cid)) for cid in LEARNED]
    + [("set-field", None, "mesh"), ("tessellation", None, "mesh")]
    + [("rfsq", "certified", "grid"), ("set-field", "certified", "grid"), ("tessellation", "tesela", "grid")]
)
WRAP_PARAMS = {("rfsq", "certified"): {"block": 8}, ("set-field", "certified"): {"block": 8, "beta": 0.05},
               ("tessellation", "tesela"): {"block": 8, "beta": 0.05}}


def child(mode: str, job: str, out: str, env: dict[str, str]) -> None:
    root = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)
    subprocess.run([sys.executable, __file__, mode, job, out], check=True, timeout=600,
                   env={**os.environ, "PYTHONPATH": path, **env})


@pytest.fixture(scope="module")
def elsewhere(states, tmp_path_factory):
    """Descriptions written here and their decodes here and in a process with other instruction sets."""
    root = tmp_path_factory.mktemp("elsewhere")
    entries, here = [], {}
    for precision in ("double", "single"):
        for cid, wrapper, kind in CASES:
            for dtype in ("float32", "float64"):
                if dtype == "float64" and wrapper is not None:
                    continue
                name = f"{precision}-{wrapper or ''}-{cid}-{kind}-{dtype}"
                state = states(cid)
                base = make(cid, kind, state, decoder_precision=precision)
                params = WRAP_PARAMS.get((cid, wrapper), {})
                codec = base if wrapper is None else wrap(wrapper, base, params)
                domain = domain_of(kind)
                x = field_of(domain, dtype)
                eps = bound(cid, x)
                kw = {} if wrapper is None else {"tau": eps * 8}
                tsd = root / f"{name}.tsd"
                tsd.write_bytes(codec.encode(x, domain, eps, **kw).to_bytes())
                entry = {"name": name, "base": cid, "wrapper": wrapper, "domain": kind, "state": str(state),
                         "params": params, "tsd": str(tsd), "dtype": dtype, "span": span(x),
                         "precision": precision}
                entries.append(entry)
                here[name] = decodes(entry)
    (root / "job.json").write_text(json.dumps(entries))
    child("decode", str(root / "job.json"), str(root / "out.npz"), ALTERNATE)
    there = np.load(root / "out.npz")
    return entries, here, there


def test_double_precision_decodes_the_same_with_other_instruction_sets(elsewhere):
    entries, here, there = elsewhere
    for e in (e for e in entries if e["precision"] == "double"):
        for key, want in here[e["name"]].items():
            got = there[f"{e['name']}/{key}"]
            if want.dtype == np.float32:
                assert np.array_equal(got, want), (e["name"], key)
            else:  # a float64 field, and every prefix (a float64 prediction)
                assert np.abs(got - want).max() <= 1e-12 * e["span"], (e["name"], key)


def test_single_precision_differs_with_other_instruction_sets(elsewhere):
    entries, here, there = elsewhere
    if str(there["capability"]) == torch.backends.cpu.get_cpu_capability():
        pytest.skip("this processor offers no other instruction set")
    moved = [
        (e["name"], key) for e in entries if e["precision"] == "single"
        for key, want in here[e["name"]].items() if not np.array_equal(there[f"{e['name']}/{key}"], want)
    ]
    assert moved


def test_encoding_twice_in_fresh_processes_gives_the_same_bytes(states, tmp_path):
    jobs = [{"base": cid, "state": str(states(cid)), "domain": kind_of(cid)} for cid in LEARNED]
    (tmp_path / "job.json").write_text(json.dumps(jobs))
    blobs = []
    for i in range(2):
        child("encode", str(tmp_path / "job.json"), str(tmp_path / f"{i}.npz"), {"PYTHONHASHSEED": str(i)})
        with np.load(tmp_path / f"{i}.npz") as z:
            blobs.append({k: z[k].tobytes() for k in z.files})
    assert blobs[0] == blobs[1] and len(blobs[0]) == len(LEARNED)


@pytest.mark.parametrize("name", list(P.DOUBLE))
def test_descriptions_written_on_windows_in_double_decode_to_the_pinned_arrays(name):
    """No platform key: the runners of another system decode what the default wrote on the machine that pinned it."""
    codec, domain, desc = P.read_double(name)
    base = desc.header["codec"]["params"]
    assert base.get("base_params", base)["decoder_precision"] == "double"
    assert np.array_equal(codec.decode(desc, domain), np.load(P.PINNED / f"{name}.npy"))


def test_the_pinned_files_of_the_new_default_stay_small():
    assert sum(f.stat().st_size for f in P.PINNED.glob("double-*")) <= 300 * 1024


# the device of a learned base ------------------------------------------------------------------------------------
def _refusals(call):
    with pytest.raises(ValueError, match="single precision"):
        call("single")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="needs CUDA"):
            call("double")


@pytest.mark.parametrize("cid", LEARNED)
def test_the_refusals_of_a_device(cid, states):
    kind = kind_of(cid)
    domain = domain_of(kind)
    x = field_of(domain)
    made = {p: make(cid, kind, states(cid), decoder_precision=p) for p in ("single", "double")}
    descs = {p: c.encode(x, domain, bound(cid, x)) for p, c in made.items()}
    codec = made["double"]
    before = (torch.are_deterministic_algorithms_enabled(), torch.get_num_threads(), torch.get_default_dtype())
    _refusals(lambda p: codec.decode(descs[p], domain, device="cuda"))
    if descs["double"].header["prefixes"]:
        _refusals(lambda p: codec.decode_prefix(descs[p], domain, 0, device="cuda"))
    with pytest.raises(ValueError, match="unknown torch device"):
        codec.decode(descs["double"], domain, device="no such device")
    assert np.array_equal(codec.decode(descs["double"], domain, device="cpu"), codec.decode(descs["double"], domain))
    assert before == (torch.are_deterministic_algorithms_enabled(), torch.get_num_threads(), torch.get_default_dtype())


@pytest.mark.parametrize("name", list(WRAPPERS))
def test_the_refusals_of_a_wrapped_base_device(name, states):
    domain = domain_of("grid")
    descs = {p: encode_wrapped(wrapper_of(name, states, p), domain)[2] for p in ("single", "double")}
    codec = wrapper_of(name, states, "double")
    _refusals(lambda p: codec.decode(descs[p], domain, base_device="cuda"))
    if isinstance(codec, CertifiedCodec) and descs["double"].header["prefixes"]:
        _refusals(lambda p: codec.decode_prefix(descs[p], domain, 0, base_device="cuda"))
    assert np.array_equal(codec.decode(descs["double"], domain, base_device="cpu"),
                          codec.decode(descs["double"], domain))


@pytest.mark.parametrize("cid", LEARNED)
def test_a_graphics_card_decodes_the_same(cid, states):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    kind = kind_of(cid)
    domain = domain_of(kind)
    x = field_of(domain)
    codec = make(cid, kind, states(cid))
    desc = codec.encode(x, domain, bound(cid, x))
    assert np.array_equal(codec.decode(desc, domain, device="cuda"), codec.decode(desc, domain))
    for p in desc.header["prefixes"]:
        got = codec.decode_prefix(desc, domain, p["level"], device="cuda")
        assert np.abs(got - codec.decode_prefix(desc, domain, p["level"])).max() <= 1e-12 * span(x)


# the second process ----------------------------------------------------------------------------------------------
def main(argv: list[str]) -> None:
    mode, job, out = argv
    torch.set_num_threads(2)
    entries = json.loads(Path(job).read_text())
    results: dict[str, np.ndarray] = {}
    if mode == "decode":
        for e in entries:
            results.update({f"{e['name']}/{k}": v for k, v in decodes(e).items()})
        results["capability"] = np.array(torch.backends.cpu.get_cpu_capability())
    else:
        for e in entries:
            domain = domain_of(e["domain"])
            x = field_of(domain)
            codec = make(e["base"], e["domain"], Path(e["state"]))
            desc = codec.encode(x, domain, bound(e["base"], x))
            results[e["base"]] = np.frombuffer(desc.to_bytes(), dtype=np.uint8)
    np.savez(out, **results)


if __name__ == "__main__":
    main(sys.argv[1:])
