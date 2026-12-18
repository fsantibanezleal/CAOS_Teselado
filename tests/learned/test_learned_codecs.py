import json
import math

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")

import torch  # noqa: E402
from learned_cases import (  # noqa: E402
    BATCH,
    CODECS,
    PARAMS,
    RATE_EPS,
    STEPS,
    eps_of,
    field_on,
    make_domain,
    max_ratio,
    measure_peak_cuda,
    trained,
)

import teselado.learned as learned  # noqa: E402
from teselado.codecs import NotApplicableError, get  # noqa: E402
from teselado.description import Description, DescriptionError  # noqa: E402
from teselado.domain import Domain  # noqa: E402

GRID_KINDS = ("grid", "latlon")
SET_KINDS = ("grid", "latlon", "mesh2d", "pointcloud")


def _roundtrip(codec, domain, x, eps):
    """Encode, pass through the byte container, decode; returns (description, decoded)."""
    desc = Description.from_bytes(codec.encode(x, domain, eps).to_bytes())
    return desc, codec.decode(desc, domain)


def _fresh(cid, seed=0, lo=-3.0, hi=5.0):
    codec = get(cid, **PARAMS[cid])
    codec.init_untrained(lo=lo, hi=hi, seed=seed)
    return codec


# S-1 to S-5: the bound ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", GRID_KINDS)
def test_vqvae_tokenizer_bound_holds(kind):
    codec, _, record = trained("vqvae")
    dom = make_domain(kind)
    for seed, dtype in ((0, "float32"), (1, "float64")):
        x = field_on(dom, seed=seed + 20, dtype=dtype, stress=True)
        eps = eps_of(x, 0.01)
        desc, dec = _roundtrip(codec, dom, x, eps)
        assert dec.dtype == x.dtype and dec.shape == x.shape
        assert max_ratio(dec, x, eps) <= 1.0
        assert [n for n, _ in desc.streams] == ["symbols", "residual", "escapes"]
    assert 0.0 < record["codebook_usage"] <= 1.0
    assert 1.0 <= record["perplexity"] <= PARAMS["vqvae"]["codebook_size"]
    assert math.isfinite(record["val_rel_l2"])


@pytest.mark.parametrize("kind", GRID_KINDS)
def test_fsq_tokenizer_bound_holds(kind):
    codec, _, _ = trained("fsq")
    dom = make_domain(kind)
    x = field_on(dom, seed=21, stress=True)
    eps = eps_of(x, 0.01)
    desc, dec = _roundtrip(codec, dom, x, eps)
    assert max_ratio(dec, x, eps) <= 1.0
    assert [n for n, _ in desc.streams] == ["symbols", "residual", "escapes"]
    assert desc.header["prefixes"] == []


def decode_flags(desc, n):
    from teselado.entropy import decode_ints

    return decode_ints(desc.stream("select"), n)


def _grid_up(err, eps):
    """The smallest value of the grid eps * 2^(k/8) that is at least err."""
    k = math.ceil(8 * math.log2(err / eps) - 1e-9)
    while eps * 2 ** (k / 8) < err:
        k += 1
    return eps * 2 ** (k / 8)


@pytest.mark.parametrize("kind", GRID_KINDS)
def test_residual_fsq_prefixes_decode(kind):
    codec, _, _ = trained("rfsq")
    dom = make_domain(kind)
    x = field_on(dom, seed=22, stress=kind == "latlon")
    eps = eps_of(x, 0.01)
    desc, dec = _roundtrip(codec, dom, x, eps)
    assert max_ratio(dec, x, eps) <= 1.0
    names = [n for n, _ in desc.streams]
    assert names == ["symbols.q0", "symbols.q1", "symbols.q2", "symbols.q3", "residual", "escapes"]
    prefixes = desc.header["prefixes"]
    assert [p["level"] for p in prefixes] == [0, 1, 2, 3]
    assert [p["streams"] for p in prefixes] == [1, 2, 3, 4]
    sizes = [len(d) for _, d in desc.streams]
    bounds = []
    for p in prefixes:
        assert p["bits"] == 8 * sum(sizes[: p["streams"]])
        pre = codec.decode_prefix(desc, dom, p["level"])
        assert pre.dtype == np.float64 and pre.shape == x.shape
        err = float(np.abs(x.astype(np.float64) - pre).max())
        assert p["bound"] >= err, (p, err)
        assert p["bound"] <= 1.25 * _grid_up(err, eps) + 1e-12, (p, err)
        assert abs(8 * math.log2(p["bound"] / eps) - round(8 * math.log2(p["bound"] / eps))) < 1e-6
        bounds.append(p["bound"])
        # only the leading streams are read: replace every later stream with other bytes
        later = [(n, d if i < p["streams"] else b"\xff" * (len(d) + 3)) for i, (n, d) in enumerate(desc.streams)]
        tampered = Description(desc.header, later)
        assert np.array_equal(codec.decode_prefix(tampered, dom, p["level"]), pre)
    assert bounds == sorted(bounds, reverse=True)
    assert bounds[0] >= bounds[-1]
    with pytest.raises(DescriptionError):
        codec.decode_prefix(desc, dom, 4)
    with pytest.raises(DescriptionError, match="domain"):
        codec.decode_prefix(desc, make_domain("grid" if kind == "latlon" else "latlon"), 0)


@pytest.mark.parametrize("kind", GRID_KINDS)
def test_learned_predictor_bound_holds(kind):
    codec, _, _ = trained("ae-predictor")
    dom = Domain.grid((70, 45)) if kind == "grid" else make_domain("latlon")
    for seed, dtype in ((0, "float32"), (1, "float64")):
        x = field_on(dom, seed=seed + 30, dtype=dtype, stress=True)
        eps = eps_of(x, 0.01)
        desc, dec = _roundtrip(codec, dom, x, eps)
        assert dec.dtype == x.dtype
        assert max_ratio(dec, x, eps) <= 1.0
        assert [n for n, _ in desc.streams] == ["select", "symbols", "residual", "escapes"]
        n_blocks = math.prod(-(-n // 32) for n in dom.shape)
        assert desc.header["streams"][0]["count"] == n_blocks
        flags = decode_flags(desc, n_blocks)
        assert set(np.unique(flags)) <= {0, 1}


@pytest.mark.parametrize("kind", SET_KINDS)
def test_set_field_tokenizer_bound_holds(kind):
    codec, _, _ = trained("set-field")
    dom = make_domain(kind)
    for seed, dtype in ((0, "float32"), (1, "float64")):
        x = field_on(dom, seed=seed + 40, dtype=dtype, stress=True)
        eps = eps_of(x, 0.01)
        desc, dec = _roundtrip(codec, dom, x, eps)
        assert dec.dtype == x.dtype and dec.shape == x.shape
        assert max_ratio(dec, x, eps) <= 1.0
        assert [n for n, _ in desc.streams] == ["symbols", "side", "residual", "escapes"]
        assert desc.header["streams"][0]["count"] == desc.header["streams"][1]["count"]


# contract -----------------------------------------------------------------------------------------------------------
def test_headers_validate_against_the_schema():
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(Description.header_schema())
    seen = set()
    for cid in CODECS:
        codec, _, _ = trained(cid)
        for kind in SET_KINDS if cid == "set-field" else GRID_KINDS:
            dom = make_domain(kind)
            x = field_on(dom, seed=50, dtype="float32" if kind == "latlon" else "float64", stress=True)
            desc = codec.encode(x, dom, eps_of(x, 0.01))
            validator.validate(desc.header)
            back = Description.from_bytes(desc.to_bytes())
            validator.validate(back.header)
            Description.check_header(back.header)
            h = back.header
            assert h["codec"]["id"] == cid
            assert h["codec"]["params"]["state_sha256"] == codec.state_sha256
            assert h["payload_bits"] == 8 * sum(s["bytes"] for s in h["streams"])
            assert len(h["prefixes"]) == (4 if cid == "rfsq" else 0)
            assert all(s["crc32"] is not None for s in h["streams"])
            json.dumps(h)
            seen.add(cid)
    assert seen == set(CODECS)


def test_untrained_network_still_bounded():
    for cid in CODECS:
        for kind in SET_KINDS if cid == "set-field" else GRID_KINDS:
            codec = _fresh(cid)
            dom = make_domain(kind)
            x = field_on(dom, seed=60, stress=True)
            eps = eps_of(x, 0.01)
            _, dec = _roundtrip(codec, dom, x, eps)
            assert max_ratio(dec, x, eps) <= 1.0, (cid, kind)


def test_state_refusal():
    dom = make_domain("grid")
    x = field_on(dom, seed=61)
    eps = eps_of(x)
    for cid in CODECS:
        a, b = _fresh(cid, seed=0), _fresh(cid, seed=1)
        assert a.state_sha256 != b.state_sha256
        desc = a.encode(x, dom, eps)
        with pytest.raises(DescriptionError) as exc:
            b.decode(desc, dom)
        assert a.state_sha256 in str(exc.value) and b.state_sha256 in str(exc.value)
        assert np.array_equal(a.decode(desc, dom), a.decode(desc, dom))
        bare = get(cid, **PARAMS[cid])
        assert bare.state_sha256 is None
        with pytest.raises(RuntimeError, match="no state"):
            bare.encode(x, dom, eps)
        with pytest.raises(RuntimeError, match="no state"):
            bare.decode(desc, dom)


def test_state_file_round_trip_and_refusals(tmp_path):
    dom = make_domain("grid")
    x = field_on(dom, seed=62)
    eps = eps_of(x)
    for cid in CODECS:
        codec, _, _ = trained(cid)
        path = tmp_path / f"{cid}.state"
        codec.save_state(path)
        other = get(cid, **PARAMS[cid])
        other.load_state(path)
        assert other.state_sha256 == codec.state_sha256 and other.state_bytes == codec.state_bytes
        assert other.encode(x, dom, eps).to_bytes() == codec.encode(x, dom, eps).to_bytes()
        wrong = get(cid, **{**PARAMS[cid], "width": PARAMS[cid].get("width", 16) + 8})
        with pytest.raises(ValueError, match="width"):
            wrong.load_state(path)
        blob = bytearray(path.read_bytes())
        blob[-1] ^= 0x01
        bad = tmp_path / f"{cid}.bad"
        bad.write_bytes(bytes(blob))
        assert other.state_sha256 != learned_hash(bad)


def learned_hash(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_determinism():
    dom = make_domain("grid")
    x = field_on(dom, seed=63, stress=True)
    eps = eps_of(x, 0.01)
    flag = torch.are_deterministic_algorithms_enabled()
    for cid in CODECS:
        codec, _, _ = trained(cid)
        n_threads = torch.get_num_threads()
        one = codec.encode(x, dom, eps).to_bytes()
        torch.set_num_threads(max(2, n_threads))
        try:
            two = codec.encode(x, dom, eps).to_bytes()
            d1 = codec.decode(Description.from_bytes(one), dom)
            d2 = codec.decode(Description.from_bytes(two), dom)
        finally:
            torch.set_num_threads(n_threads)
        assert one == two, cid
        assert np.array_equal(d1, d2)
        assert torch.get_num_threads() == n_threads and torch.are_deterministic_algorithms_enabled() == flag
        assert codec.bit_exact_decode is False


def test_training_lowers_the_rate():
    for cid in CODECS:
        codec, dom, record = trained(cid)
        untrained = get(cid, **PARAMS[cid])
        untrained.init_untrained(lo=record["lo"], hi=record["hi"], seed=0)
        bits_t = bits_u = 0
        for seed in (70, 71, 72):
            x = field_on(dom, seed=seed)
            eps = eps_of(x, RATE_EPS.get(cid, 0.05))
            bits_t += codec.encode(x, dom, eps).payload_bits
            bits_u += untrained.encode(x, dom, eps).payload_bits
        assert bits_t < bits_u, (cid, bits_t, bits_u)


# edge cases ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", CODECS)
def test_constant_tiny_and_odd_fields(cid):
    codec, _, _ = trained(cid)
    domains = [Domain.grid(s) for s in ((5, 7), (1, 1), (1, 40), (33, 3))] + [make_domain("latlon")]
    for dom in domains:
        for x in (np.full(dom.shape, 3.25, dtype="float32"), np.zeros(dom.shape), field_on(dom, seed=80, stress=True)):
            eps = 0.01 * max(1.0, float(np.ptp(x)))
            _, dec = _roundtrip(codec, dom, x, eps)
            assert dec.shape == x.shape and max_ratio(dec, x, eps) <= 1.0, (cid, dom.shape)


def test_latlon_wrap_is_circular_in_longitude_and_replicated_in_latitude():
    from teselado.learned.nets import pad_field

    a = np.arange(12.0).reshape(3, 4)
    p = pad_field(a, "latlon", 8)
    assert p.shape == (8, 8)
    assert np.array_equal(p[:3, 4:], a[:, :4])  # longitude wraps around
    assert np.array_equal(p[3:, :4], np.repeat(a[-1:, :], 5, axis=0))  # latitude repeats the last row
    g = pad_field(a, "grid", 8)
    assert np.array_equal(g[:3, 4:6], a[:, [2, 1]])  # a grid reflects


@pytest.mark.parametrize("cid", CODECS)
def test_not_applicable_domains(cid):
    codec, _, _ = trained(cid)
    for kind in ("grid3", "pointcloud3d") + (() if cid == "set-field" else ("mesh2d", "pointcloud")):
        dom = make_domain(kind)
        x = field_on(dom, seed=81) if dom.shape is not None else np.random.default_rng(0).random(dom.n_values)
        with pytest.raises(NotApplicableError):
            codec.encode(x, dom, 0.01)
    with pytest.raises(NotApplicableError):
        codec.encode(np.linspace(0, 1, 50), Domain.grid((50,)), 0.01)


def test_fit_validates_its_arguments():
    dom = make_domain("grid")
    codec = get("fsq", **PARAMS["fsq"])
    fields = [field_on(dom, seed=s) for s in range(3)]
    with pytest.raises(ValueError, match="precision"):
        codec.fit(fields, dom, steps=2, batch=2, precision="fp64")
    with pytest.raises(ValueError, match="bf16"):
        codec.fit(fields, dom, steps=2, batch=2, precision="bf16", device="cpu")
    with pytest.raises(ValueError, match="steps"):
        codec.fit(fields, dom, steps=0, batch=2)
    with pytest.raises(ValueError, match="shape"):
        codec.fit([np.zeros((4, 4))], dom, steps=2, batch=2)
    bad = fields[0].copy()
    bad[3, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        codec.fit([bad], dom, steps=2, batch=2)
    with pytest.raises(ValueError, match="at least one"):
        codec.fit([], dom, steps=2, batch=2)
    vq = get("vqvae", downsample=8, width=16, latent_dim=8, codebook_size=512)
    with pytest.raises(ValueError, match="codebook_size"):
        vq.fit(fields, dom, steps=2, batch=1)  # 36 latent vectors for 512 codes
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            codec.fit(fields, dom, steps=2, batch=2, device="cuda")


def test_fit_is_deterministic_for_a_seed():
    dom = make_domain("grid")
    fields = [field_on(dom, seed=s) for s in range(4)]
    hashes = set()
    for _ in range(2):
        c = get("fsq", **PARAMS["fsq"])
        c.fit(fields, dom, steps=12, batch=4, lr=1e-3, warmup=2, seed=7, eval_every=6)
        hashes.add(c.state_sha256)
    assert len(hashes) == 1
    c = get("fsq", **PARAMS["fsq"])
    c.fit(fields, dom, steps=12, batch=4, lr=1e-3, warmup=2, seed=8, eval_every=6)
    assert c.state_sha256 not in hashes


def test_set_field_fits_on_a_point_cloud_and_a_mesh():
    for kind in ("pointcloud", "mesh2d"):
        dom = make_domain(kind)
        fields = [field_on(dom, seed=s) for s in range(4)]
        c = get("set-field", **PARAMS["set-field"])
        rec = c.fit(fields, dom, steps=10, batch=8, lr=1e-3, warmup=2, eval_every=5)
        assert rec["steps"] == 10 and rec["device"] == "cpu" and rec["precision"] == "fp32"
        x = field_on(dom, seed=9, stress=True)
        eps = eps_of(x, 0.01)
        _, dec = _roundtrip(c, dom, x, eps)
        assert max_ratio(dec, x, eps) <= 1.0


def test_training_record_fields():
    for cid in CODECS:
        _, _, rec = trained(cid)
        for key in ("steps", "epochs", "batch", "lr", "seed", "device", "precision", "val_rel_l2", "selected_step"):
            assert key in rec, (cid, key)
        assert rec["steps"] == STEPS[cid] and rec["batch"] == BATCH[cid] and rec["epochs"] >= 1
        assert rec["device"] == "cpu" and rec["precision"] == "fp32" and rec["seed"] == 0
        assert ("codebook_usage" in rec) == (cid == "vqvae")


# checkpoints --------------------------------------------------------------------------------------------------------
def test_checkpoint_round_trip_and_hash_refusal(tmp_path):
    dom = make_domain("grid")
    x = field_on(dom, seed=90, stress=True)
    eps = eps_of(x, 0.01)
    for cid in CODECS:
        codec, _, record = trained(cid)
        path = tmp_path / f"{cid}.pt"
        ck = learned.save_checkpoint(codec, path)
        assert ck.bytes == path.stat().st_size and len(ck.sha256) == 64
        arch = ck.architecture
        assert arch["name"] == cid and arch["n_parameters"] > 0 and "state_sha256" not in arch["params"]
        json.dumps(arch)
        assert ck.training["steps"] == record["steps"] and ck.training["device"] == "cpu"
        assert set(ck.training) >= {"epochs", "steps", "batch", "lr", "seed", "device", "precision"}
        assert all(isinstance(v, (int, float)) for v in ck.metrics.values())
        back = learned.load_checkpoint(path, ck.sha256, ck.bytes)
        assert type(back) is type(codec) and back.state_sha256 == codec.state_sha256
        assert back.encode(x, dom, eps).to_bytes() == codec.encode(x, dom, eps).to_bytes()
        wrong = "0" * 64
        with pytest.raises(ValueError) as exc:
            learned.load_checkpoint(path, wrong, ck.bytes)
        assert wrong in str(exc.value) and ck.sha256 in str(exc.value)
        with pytest.raises(ValueError) as exc:
            learned.load_checkpoint(path, ck.sha256, ck.bytes + 1)
        assert str(ck.bytes) in str(exc.value) and str(ck.bytes + 1) in str(exc.value)
        blob = bytearray(path.read_bytes())
        blob[len(blob) // 2] ^= 0xFF
        path.write_bytes(bytes(blob))
        with pytest.raises(ValueError, match="sha256"):
            learned.load_checkpoint(path, ck.sha256)


def test_checkpoint_needs_a_training_record(tmp_path):
    codec = _fresh("fsq")
    with pytest.raises(ValueError, match="training"):
        learned.save_checkpoint(codec, tmp_path / "x.pt")
    ck = learned.save_checkpoint(codec, tmp_path / "x.pt", training={
        "epochs": 1, "steps": 1, "batch": 1, "lr": 1e-3, "seed": 0, "device": "cpu", "precision": "fp32"})
    assert ck.training["steps"] == 1


# memory -------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cid", CODECS)
def test_memory_budget_on_cuda(cid, capsys):
    peak = measure_peak_cuda(cid)
    print(f"peak CUDA memory {cid}: {peak / 2**30:.3f} GiB ({peak} bytes)")
    assert peak <= 2.5e9, (cid, peak)
