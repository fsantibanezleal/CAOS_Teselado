import copy
import json
import struct

import numpy as np
import pytest

import teselado
from teselado.codecs import NotApplicableError, available, get
from teselado.description import (
    Description,
    DescriptionError,
    StreamSpec,
    header_schema,
    make_description,
    make_header,
)
from teselado.domain import Domain

jsonschema = pytest.importorskip("jsonschema")


def _desc(prefixes=(), conservation=None):
    d = Domain.grid((4, 4))
    return make_description(
        codec_id="demo",
        params={"order": 1},
        domain=d,
        dtype="float32",
        value_min=0.0,
        value_max=1.0,
        eps=0.1,
        eps_rel=0.1,
        conservation=conservation,
        streams=[
            StreamSpec("a", "residual", "ans-static", 16, b"\x01" * 10),
            StreamSpec("b", "side", "raw", 3, b"\x02" * 6),
            StreamSpec("c", "escapes", "raw", 0, b""),
        ],
        prefixes=prefixes,
    )


def _raw(header, body):
    h = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return b"TSD1" + struct.pack("<I", len(h)) + h + body


def test_round_trip_and_accessors():
    desc = _desc()
    data = desc.to_bytes()
    assert data[:4] == b"TSD1"
    (hl,) = struct.unpack("<I", data[4:8])
    assert json.loads(data[8 : 8 + hl]) == desc.header
    back = Description.from_bytes(data)
    assert back.header == desc.header and back.streams == desc.streams
    assert back.stream("a") == b"\x01" * 10 and back.stream("c") == b""
    assert back.payload_bits == 8 * 16 == desc.header["payload_bits"]
    assert back.bpv == 8 * 16 / 16
    assert back.to_bytes() == data
    with pytest.raises(KeyError):
        back.stream("zzz")
    assert desc.header["codec"]["engine_version"] == teselado.__version__
    assert header_schema()["title"] == "DescriptionHeader"
    assert Description.header_schema()["title"] == "DescriptionHeader"


def test_make_header_fills_offsets_and_payload():
    desc = _desc()
    st = desc.header["streams"]
    assert [s["offset"] for s in st] == [0, 10, 16]
    assert [s["bytes"] for s in st] == [10, 6, 0]
    h = make_header(
        codec_id="x",
        params={},
        domain=Domain.grid((2,)),
        dtype="float64",
        value_min=-1,
        value_max=2,
        eps=1.0,
        streams=[StreamSpec("s", "residual", "raw", 2, b"1234")],
    )
    assert h["payload_bits"] == 32 and h["bound"]["eps_rel"] is None and h["conservation"] is None
    assert h["prefixes"] == []


def test_each_broken_rule_raises_description_error_naming_it():
    desc = _desc()
    body = b"".join(b for _, b in desc.streams)
    good = desc.header

    def broken(mutate, body=body):
        h = copy.deepcopy(good)
        mutate(h)
        return _raw(h, body)

    def expect(data, match):
        with pytest.raises(DescriptionError, match=match):
            Description.from_bytes(data)

    expect(b"XSD1" + desc.to_bytes()[4:], "magic")
    expect(b"TS", "magic|short")
    expect(desc.to_bytes()[:7], "short|header length")
    expect(desc.to_bytes()[:12], "header")
    hl = struct.unpack("<I", desc.to_bytes()[4:8])[0]
    expect(desc.to_bytes()[:8 + hl - 1], "header")
    expect(desc.to_bytes()[:-1], "stream")  # truncated stream
    expect(desc.to_bytes() + b"\x00", "trailing|stream")  # extra bytes
    expect(broken(lambda h: h["streams"][1].update(offset=11)), "offset")
    expect(broken(lambda h: h.update(payload_bits=h["payload_bits"] + 8)), "payload_bits")
    expect(broken(lambda h: h["streams"][0].update(bytes=11)), "stream|payload|offset")
    expect(broken(lambda h: h.pop("bound")), "bound")
    expect(broken(lambda h: h["bound"].update(eps=-1.0)), "eps")
    expect(broken(lambda h: h["domain"].update(n_values=15)), "n_values")
    expect(broken(lambda h: h["codec"].update(engine_version="x")), "engine_version")
    expect(broken(lambda h: h.update(extra=1)), "extra")
    expect(broken(lambda h: h["streams"][0].update(role="nope")), "role")
    # a header that is valid JSON but not canonical
    h = json.dumps(good, indent=1).encode()
    expect(b"TSD1" + struct.pack("<I", len(h)) + h + body, "canonical")
    expect(b"TSD1" + struct.pack("<I", 3) + b"{x}" + body, "JSON|json")
    expect(b"TSD1" + struct.pack("<I", 2) + b"\xff\xfe" + body, "UTF-8|utf")
    expect(_raw([1, 2], body), "object")


def test_prefix_rules():
    ok = [
        {"level": 0, "streams": 1, "bits": 80, "bound": 1.0},
        {"level": 1, "streams": 2, "bits": 128, "bound": 0.5},
    ]
    assert Description.from_bytes(_desc(prefixes=ok).to_bytes()).header["prefixes"] == ok
    body = b"\x01" * 10 + b"\x02" * 6

    def with_prefixes(p):
        h = copy.deepcopy(_desc().header)
        h["prefixes"] = p
        return _raw(h, body)

    cases = {
        "level": [dict(ok[0]), dict(ok[1], level=0)],
        "streams": [dict(ok[0], streams=2), dict(ok[1], streams=1)],
        "bits": [dict(ok[0]), dict(ok[1], bits=40)],
        "bound": [dict(ok[0]), dict(ok[1], bound=2.0)],
        "at most": [dict(ok[0], streams=4)],
    }
    for name, p in cases.items():
        with pytest.raises(DescriptionError, match=name):
            Description.from_bytes(with_prefixes(p))


def test_headers_validate_against_the_schema():
    schema = header_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    rng = np.random.default_rng(0)
    assert "lorenzo" in available()
    pts = rng.random((60, 2))
    tri = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64)
    cases = [
        (Domain.grid((9,)), rng.normal(size=9)),
        (Domain.grid((6, 7)), rng.normal(size=(6, 7)).astype("float32")),
        (Domain.grid((3, 4, 5)), rng.normal(size=(3, 4, 5))),
        (Domain.latlon(np.arange(5.0), np.arange(8.0)), rng.normal(size=(5, 8))),
        (Domain.mesh2d(pts, tri), rng.normal(size=60)),
        (Domain.pointcloud(pts), rng.normal(size=60).astype("float32")),
    ]
    for codec_id in available():
        codec = get(codec_id)
        if getattr(codec, "trainable", False):
            continue  # needs a fitted state; tests/codecs/test_headers.py covers the trainable codecs
        for dom, x in cases:
            # conserving codecs need a tolerance, and offset-grid takes its offset count from one
            kw = {"tau": 0.5} if codec.supports_conservation or codec_id == "offset-grid" else {}
            try:
                desc = codec.encode(x, dom, 1e-2, eps_rel=1e-3, value_range=(float(x.min()), float(x.max())), **kw)
            except NotApplicableError:
                continue  # e.g. sperr on a 1D array
            validator.validate(desc.header)
            validator.validate(Description.from_bytes(desc.to_bytes()).header)
    # our own built-in validator agrees with jsonschema on valid and invalid headers
    bad = copy.deepcopy(_desc().header)
    bad["bound"]["eps"] = 0
    assert not validator.is_valid(bad)
    with pytest.raises(DescriptionError):
        Description.check_header(bad)
    validator.validate(_desc(conservation={"tau": 0.5, "regions": "blocks", "n_regions": 4,
                                           "weights": "cell-volume"}).header)


def test_container_rules_beyond_the_schema():
    schema_valid = _desc().header
    validator = jsonschema.Draft202012Validator(header_schema())

    def check(mutate):
        h = copy.deepcopy(schema_valid)
        mutate(h)
        assert validator.is_valid(h), "the case must be schema-valid so the rule is the only failure"
        with pytest.raises(DescriptionError):
            Description.check_header(h)

    check(lambda h: h["streams"][1].update(offset=3))                      # non-contiguous
    check(lambda h: h["streams"][0].update(offset=1))                      # does not start at 0
    check(lambda h: h.update(payload_bits=0))                              # payload_bits
    check(lambda h: h["domain"].update(n_values=17))                       # n_values vs shape
    check(lambda h: h.update(prefixes=[{"level": 1, "streams": 1, "bits": 1, "bound": 1},
                                       {"level": 1, "streams": 2, "bits": 2, "bound": 1}]))
    check(lambda h: h.update(prefixes=[{"level": 0, "streams": 2, "bits": 9, "bound": 1},
                                       {"level": 1, "streams": 1, "bits": 9, "bound": 1}]))
    check(lambda h: h.update(prefixes=[{"level": 0, "streams": 1, "bits": 9, "bound": 1},
                                       {"level": 1, "streams": 2, "bits": 8, "bound": 1}]))
    check(lambda h: h.update(prefixes=[{"level": 0, "streams": 1, "bits": 9, "bound": 1},
                                       {"level": 1, "streams": 2, "bits": 9, "bound": 1.5}]))
    check(lambda h: h.update(prefixes=[{"level": 0, "streams": 9, "bits": 9, "bound": 1}]))
    # and the valid header passes
    Description.check_header(copy.deepcopy(schema_valid))


# contract description 1.1.0: per-stream CRC-32 ---------------------------------------------------------------------


def test_make_header_writes_a_crc32_per_stream():
    import zlib

    d = _desc()
    for entry, (_, data) in zip(d.header["streams"], d.streams):
        assert entry["crc32"] == zlib.crc32(data)


def test_a_flipped_stream_bit_is_refused_by_from_bytes():
    blob = bytearray(_desc().to_bytes())
    blob[-7] ^= 0x10  # inside stream "b"
    with pytest.raises(DescriptionError, match="crc32"):
        Description.from_bytes(bytes(blob))


def test_every_single_bit_flip_in_the_streams_of_a_real_description_is_detected():
    d = Domain.grid((32, 24))
    x = np.cumsum(np.random.default_rng(3).normal(size=(32, 24)), axis=0)
    codec = get("lorenzo")
    blob = codec.encode(x, d, 1e-2).to_bytes()
    hl = struct.unpack("<I", blob[4:8])[0]
    start = 8 + hl
    rng = np.random.default_rng(4)
    for pos in rng.integers(start, len(blob), size=300):
        bad = bytearray(blob)
        bad[int(pos)] ^= 1 << int(rng.integers(0, 8))
        with pytest.raises(DescriptionError):
            codec.decode(Description.from_bytes(bytes(bad)), d)


def test_a_header_without_crc32_still_reads():
    h = copy.deepcopy(_desc().header)
    del h["crc32"]  # a header written before 1.2.0 has no seal either
    for s in h["streams"]:
        del s["crc32"]
    body = b"\x01" * 10 + b"\x02" * 6
    got = Description.from_bytes(_raw(h, body))
    assert got.stream("a") == b"\x01" * 10


def test_crc32_must_be_an_unsigned_32_bit_integer():
    validator = jsonschema.Draft202012Validator(header_schema())
    h = copy.deepcopy(_desc().header)
    h["streams"][0]["crc32"] = 2**32
    assert not validator.is_valid(h)
    with pytest.raises(DescriptionError):
        Description.check_header(h)
