"""The header carries its own CRC-32, and the offsets decoder trusts nothing it has not computed."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from field_helpers import resealed

from teselado import offsets as O
from teselado.codecs.base import get
from teselado.description import Description, DescriptionError, seal
from teselado.domain import Domain


def _case(codec="certified", **params):
    x = np.sin(np.arange(4096.0) / 50).reshape(64, 64) + 0.01 * np.random.default_rng(0).standard_normal((64, 64))
    dom = Domain.grid((64, 64))
    params.setdefault("block", 8)
    c = get(codec, **params)
    kw = {} if codec != "certified" else {"tau": 0.01 * 0.01 * 64}
    return c, dom, c.encode(x, dom, 0.01, **kw), x


def test_the_encoders_seal_the_header_and_a_header_without_the_property_decodes():
    codec, dom, desc, x = _case()
    assert desc.header["crc32"] == seal(desc.header)["crc32"]
    assert Description.from_bytes(desc.to_bytes()).header == desc.header
    old = {k: v for k, v in desc.header.items() if k != "crc32"}
    plain = Description(old, list(desc.streams))
    got = codec.decode(Description.from_bytes(plain.to_bytes()), dom)
    assert np.array_equal(got, codec.decode(desc, dom))


def test_every_single_digit_change_of_the_header_is_refused_by_from_bytes():
    _, _, desc, _ = _case()
    raw = desc.to_bytes()
    length = int.from_bytes(raw[4:8], "little")
    head = raw[8 : 8 + length]
    where = [i for i, c in enumerate(head) if chr(c).isdigit()]
    params = head.index(b'"params"'), head.index(b'"domain"')
    assert [i for i in where if params[0] < i < params[1]]
    for i in where:
        for d in b"0123456789":
            if d == head[i]:
                continue
            bad = raw[: 8 + i] + bytes([d]) + raw[9 + i :]
            with pytest.raises(DescriptionError):
                Description.from_bytes(bad)


def test_other_spacing_and_an_altered_nested_property_are_refused():
    _, _, desc, _ = _case()
    raw = desc.to_bytes()
    length = int.from_bytes(raw[4:8], "little")
    spaced = json.dumps(desc.header, sort_keys=True).encode()
    with pytest.raises(DescriptionError):
        Description.from_bytes(raw[:4] + len(spaced).to_bytes(4, "little") + spaced + raw[8 + length :])
    header = copy.deepcopy(desc.header)
    header["codec"]["params"]["delta"] = float(np.nextafter(header["codec"]["params"]["delta"], 1.0))
    with pytest.raises(DescriptionError, match="crc32"):
        Description(header, list(desc.streams)).to_bytes()


@pytest.mark.parametrize("codec", ["certified", "offset-grid"])
@pytest.mark.parametrize("count", [1, 201, 10**10])
def test_an_altered_offset_count_is_refused_by_decode(codec, count):
    c, dom, desc, _ = _case(codec, offset_count=200)
    header = copy.deepcopy(desc.header)
    header["codec"]["params"]["offset_count"] = count
    with pytest.raises(DescriptionError, match="crc32"):
        c.decode(Description(header, list(desc.streams)), dom)


def test_the_other_decoders_refuse_an_altered_header():
    c, dom, desc, x = _case()
    header = copy.deepcopy(desc.header)
    header["bound"]["eps"] = 0.02
    bad = Description(header, list(desc.streams))
    with pytest.raises(DescriptionError, match="crc32"):
        bad.truncate(1)
    with pytest.raises(DescriptionError, match="crc32"):
        bad.validate()
    plain = get("lorenzo")
    d = plain.encode(x, dom, 0.01)
    header = copy.deepcopy(d.header)
    header["bound"]["eps"] = 0.02
    bad = Description(header, list(d.streams))
    for call in (plain.decode, plain.residual_parts):
        with pytest.raises(DescriptionError, match="crc32"):
            call(bad, dom)


def test_truncate_leaves_a_sealed_header():
    _, _, desc, _ = _case()
    cut = desc.truncate(1)
    assert cut.header["crc32"] == seal(cut.header)["crc32"]
    Description.from_bytes(cut.to_bytes())


@pytest.mark.parametrize("codec", ["certified", "offset-grid"])
def test_a_sealed_header_with_an_absurd_offset_count_asks_for_no_memory(codec):
    c, dom, desc, _ = _case(codec, offset_count=200)
    header = copy.deepcopy(desc.header)
    header["codec"]["params"]["offset_count"] = 10**10
    with pytest.raises(DescriptionError, match="65536"):
        c.decode(resealed(header, desc.streams), dom)


@pytest.mark.parametrize("codec", ["certified", "offset-grid"])
def test_an_offsets_stream_with_one_offset_is_refused(codec):
    c, dom, desc, _ = _case(codec, offset_count=200)
    header = copy.deepcopy(desc.header)
    header["codec"]["params"]["offset_count"] = 1
    with pytest.raises(DescriptionError, match="offsets"):
        c.decode(resealed(header, desc.streams), dom)


@pytest.mark.parametrize("step", [0.0137, 2.0, 3.1e-7])
def test_the_offset_of_an_index_is_the_entry_of_the_table(step):
    for k in range(1, 5001):
        j = np.arange(k)
        assert np.array_equal(O.offset_of(step, k, j), O.offset_table(step, k)), k


def test_a_number_that_overflows_to_infinity_is_a_description_error():
    _, _, desc, _ = _case()
    raw = desc.to_bytes()
    length = int.from_bytes(raw[4:8], "little")
    head = raw[8 : 8 + length].replace(b'"eps":0.01', b'"eps":1e999')
    assert head != raw[8 : 8 + length]
    with pytest.raises(DescriptionError):
        Description.from_bytes(raw[:4] + len(head).to_bytes(4, "little") + head + raw[8 + length :])
