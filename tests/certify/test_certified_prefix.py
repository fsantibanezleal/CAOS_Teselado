"""Prefix propagation of the certified wrapper: the base's prefixes, the anchor first, decode_prefix by delegation."""
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vector_quantize_pytorch")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "learned"))

from learned_cases import eps_of, field_on, trained  # noqa: E402

import teselado.learned  # noqa: E402,F401  (registers rfsq)
from teselado.certify import CertifiedCodec  # noqa: E402
from teselado.codecs import get  # noqa: E402
from teselado.description import Description, DescriptionError  # noqa: E402


def _case(anchor):
    base, domain, _ = trained("rfsq")
    x = field_on(domain, seed=21)
    eps = eps_of(x, 0.05)
    codec = CertifiedCodec.with_base(base, anchor=anchor, beta=0.05)
    return codec, base, domain, x, eps, codec.encode(x, domain, eps, tau=4 * eps)


def test_a_base_without_prefixes_gives_a_wrapper_that_is_not_progressive():
    domain = trained("rfsq")[1]
    x = field_on(domain, seed=21)
    eps = eps_of(x, 0.05)
    codec = CertifiedCodec(base="lorenzo", anchor="none")
    desc = codec.encode(x, domain, eps, tau=4 * eps)
    assert desc.header["prefixes"] == []
    with pytest.raises(DescriptionError, match="not progressive"):
        codec.decode_prefix(desc, domain, 0)


@pytest.mark.parametrize("anchor", ["none", "means"])
def test_the_wrapper_carries_the_base_prefixes_and_decodes_them(anchor):
    codec, base, domain, x, eps, desc = _case(anchor)
    lead = 1 if anchor == "means" else 0
    assert desc.header["codec"]["params"]["anchor"] == anchor
    if lead:
        assert desc.streams[0][0] == "anchor"
    prefixes = desc.header["prefixes"]
    assert [p["level"] for p in prefixes] == list(range(base.n_quantizers))
    names = [n for n, _ in desc.streams]
    for p in prefixes:
        assert names[lead : p["streams"]] == [f"base.symbols.q{q}" for q in range(p["streams"] - lead)]
        assert p["bits"] == 8 * sum(len(d) for _, d in desc.streams[: p["streams"]])
    for p in prefixes:
        y = codec.decode_prefix(desc, domain, p["level"])
        assert y.dtype == np.float64 and y.shape == x.shape
        assert float(np.abs(y - x.astype(np.float64)).max()) <= p["bound"]
        short = Description.from_bytes(desc.truncate(p["streams"]).to_bytes())
        assert np.array_equal(codec.decode_prefix(short, domain, p["level"]), y)
        with pytest.raises(DescriptionError):
            codec.decode(short, domain)


def test_certified_prefix_reads_only_the_leading_streams():
    codec, base, domain, x, eps, desc = _case("means")
    p = desc.header["prefixes"][1]
    y = codec.decode_prefix(desc, domain, p["level"])
    streams = [(n, d if i < p["streams"] else bytes(len(d))) for i, (n, d) in enumerate(desc.streams)]
    other = Description(desc.header, streams)
    assert np.array_equal(codec.decode_prefix(other, domain, p["level"]), y)
    with pytest.raises(DescriptionError):
        codec.decode_prefix(desc, domain, 99)


def test_a_wrapper_with_a_trained_base_decodes_and_refuses_another_state():
    codec, base, domain, x, eps, desc = _case("none")
    y = codec.decode(Description.from_bytes(desc.to_bytes()), domain)
    assert float(np.abs(y.astype(np.float64) - x).max()) <= eps
    fresh = CertifiedCodec(**desc.header["codec"]["params"])
    with pytest.raises(RuntimeError):
        fresh.decode(desc, domain)
    other = get("rfsq", **base.arch_params()).init_untrained(seed=5)
    wrong = CertifiedCodec.with_base(other, anchor="none", beta=0.05)
    with pytest.raises(DescriptionError, match="state"):
        wrong.decode(desc, domain)
