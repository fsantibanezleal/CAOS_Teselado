import json

import pytest
from codec_cases import ALL, applicable, field_for, fitted, make_domain

from teselado.description import Description

jsonschema = pytest.importorskip("jsonschema")

KINDS = ["grid1", "grid2", "grid3", "latlon", "mesh2d", "pointcloud"]


def test_every_codec_header_validates():
    validator = jsonschema.Draft202012Validator(Description.header_schema())
    seen = set()
    for cid in ALL:
        for kind in KINDS:
            dom = make_domain(kind)
            if not applicable(cid, dom):
                continue
            x = field_for(dom, dtype="float32" if kind == "grid2" else "float64")
            c = fitted(cid, dom)
            desc = c.encode(x, dom, 1e-3 * float(x.max() - x.min()))
            validator.validate(desc.header)
            back = Description.from_bytes(desc.to_bytes())
            validator.validate(back.header)
            Description.check_header(back.header)
            assert back.header["codec"]["id"] == cid
            assert back.header["payload_bits"] == 8 * sum(s["bytes"] for s in back.header["streams"])
            json.dumps(back.header)
            for s in back.header["streams"]:
                assert s["crc32"] is not None
            seen.add(cid)
    assert seen == set(ALL)
