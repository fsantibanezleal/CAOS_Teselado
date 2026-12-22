"""Description.truncate and the default Codec.decode_prefix."""
import numpy as np
import pytest

from teselado.codecs import get
from teselado.description import Description, DescriptionError, StreamSpec, make_description
from teselado.domain import Domain


def _progressive():
    return make_description(
        codec_id="demo",
        params={},
        domain=Domain.grid((4, 4)),
        dtype="float32",
        value_min=0.0,
        value_max=1.0,
        eps=0.1,
        streams=[
            StreamSpec("a", "side", "raw", 1, b"\x01" * 3),
            StreamSpec("b", "symbols", "raw", 1, b"\x02" * 5),
            StreamSpec("c", "symbols", "raw", 1, b"\x03" * 7),
            StreamSpec("escapes", "escapes", "raw", 0, b""),
        ],
        prefixes=[
            {"level": 0, "streams": 2, "bits": 64, "bound": 0.8},
            {"level": 1, "streams": 3, "bits": 120, "bound": 0.4},
        ],
    )


def test_truncate_keeps_the_leading_streams_and_the_prefixes_that_fit():
    d = _progressive()
    t = d.truncate(2)
    assert [n for n, _ in t.streams] == ["a", "b"]
    assert [e["name"] for e in t.header["streams"]] == ["a", "b"]
    assert t.payload_bits == 8 * (3 + 5)
    assert [p["level"] for p in t.header["prefixes"]] == [0]
    assert len(d.streams) == 4 and len(d.header["prefixes"]) == 2  # the source is untouched
    back = Description.from_bytes(t.to_bytes())
    assert back.header == t.header and back.streams == t.streams
    assert [p["level"] for p in d.truncate(3).header["prefixes"]] == [0, 1]
    assert d.truncate(1).header["prefixes"] == []
    assert Description.from_bytes(d.truncate(4).to_bytes()).header == d.header


def test_truncate_refuses_a_count_outside_the_streams():
    d = _progressive()
    for n in (0, -1, 5):
        with pytest.raises(DescriptionError, match="truncate"):
            d.truncate(n)


def test_a_codec_that_is_not_progressive_refuses_decode_prefix():
    domain = Domain.grid((16, 16))
    x = np.cumsum(np.random.default_rng(0).normal(size=(16, 16)), axis=0).astype("float32")
    codec = get("lorenzo")
    desc = codec.encode(x, domain, 0.1)
    with pytest.raises(DescriptionError, match="codec lorenzo is not progressive"):
        codec.decode_prefix(desc, domain, 0)
