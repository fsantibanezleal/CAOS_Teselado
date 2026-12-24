"""The description container (contract description 1.2.0).

Layout: ``b"TSD1" + uint32_le(len(header)) + header + streams`` with the header in canonical JSON (sorted keys,
separators ``,`` and ``:``, UTF-8) and the streams concatenated in header order. The header is validated against
``teselado/schemas/description.schema.json`` and against the rules the schema cannot state
(see :meth:`Description.check_header`). Since 1.2.0 every encoder seals the header with its own ``crc32``
(:func:`seal`): the CRC-32 of the canonical JSON of the header without that property. A header without it, written
before 1.2.0, is read as before.
"""
from __future__ import annotations

import copy
import json
import re
import struct
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any, Sequence

import numpy as np

import teselado
from teselado.domain import Domain

MAGIC = b"TSD1"


class DescriptionError(ValueError):
    """A corrupted, truncated or inconsistent description container; the message names the failed check."""


@lru_cache(maxsize=1)
def _schema_text() -> str:
    return resources.files("teselado").joinpath("schemas/description.schema.json").read_text(encoding="utf-8")


def header_schema() -> dict[str, Any]:
    """The JSON schema of the description header, from the package data."""
    return json.loads(_schema_text())


# A validator for the subset of JSON Schema the contract uses, so the core needs no jsonschema dependency; the tests
# cross-check it against jsonschema (Draft 2020-12).
def _is_type(value: Any, t: str) -> bool:
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "string":
        return isinstance(value, str)
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        if isinstance(value, float):
            return value.is_integer()
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def _schema_errors(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    errs: list[str] = []
    if "const" in schema and value != schema["const"]:
        errs.append(f"{path}: must be {schema['const']!r}, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, t) for t in types):
            errs.append(f"{path}: expected {'|'.join(types)}, got {type(value).__name__}")
            return errs
    if "oneOf" in schema:
        results = [_schema_errors(value, alt, path) for alt in schema["oneOf"]]
        ok = sum(1 for r in results if not r)
        if ok != 1:
            detail = "; ".join(r[0] for r in results if r)
            errs.append(f"{path}: matches {ok} of the {len(results)} allowed forms ({detail})")
    if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
        errs.append(f"{path}: {value!r} does not match {schema['pattern']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: {value} is above the maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and not value > schema["exclusiveMinimum"]:
            errs.append(f"{path}: {value} must be greater than {schema['exclusiveMinimum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errs.append(f"{path}: missing required property {name!r}")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in props:
                    errs.append(f"{path}: additional property {name!r} is not allowed")
        for name, sub in props.items():
            if name in value:
                errs.extend(_schema_errors(value[name], sub, f"{path}.{name}"))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append(f"{path}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append(f"{path}: allows at most {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                errs.extend(_schema_errors(item, schema["items"], f"{path}[{i}]"))
    return errs


def _canonical(header: dict[str, Any]) -> bytes:
    text = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return text.encode("utf-8")


def _seal_of(header: dict[str, Any]) -> int:
    return zlib.crc32(_canonical({k: v for k, v in header.items() if k != "crc32"}))


def seal(header: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``header`` with ``crc32``, the CRC-32 of its canonical JSON without that property."""
    out = copy.deepcopy(header)
    out["crc32"] = _seal_of(out)
    return out


@dataclass(frozen=True)
class StreamSpec:
    """One stream of a description before its header entry exists."""

    name: str
    role: str
    coder: str
    count: int
    data: bytes


def make_header(
    *,
    codec_id: str,
    params: dict[str, Any],
    domain: Domain,
    dtype: str,
    value_min: float,
    value_max: float,
    eps: float,
    eps_rel: float | None = None,
    conservation: dict[str, Any] | None = None,
    streams: Sequence[StreamSpec],
    prefixes: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build a header; stream offsets, byte counts and ``payload_bits`` are filled from the stream specs."""
    entries = []
    offset = 0
    for s in streams:
        entries.append(
            {
                "name": s.name,
                "role": s.role,
                "coder": s.coder,
                "offset": offset,
                "bytes": len(s.data),
                "count": int(s.count),
                "crc32": zlib.crc32(s.data),
            }
        )
        offset += len(s.data)
    header = {
        "schema": "teselado.description/v1",
        "codec": {"id": codec_id, "engine_version": teselado.__version__, "params": json.loads(json.dumps(params))},
        "domain": domain.to_header(),
        "value": {"dtype": np.dtype(dtype).name, "min": float(value_min), "max": float(value_max)},
        "bound": {"norm": "linf", "eps": float(eps), "eps_rel": None if eps_rel is None else float(eps_rel)},
        "conservation": json.loads(json.dumps(conservation)),
        "streams": entries,
        "prefixes": [dict(p) for p in prefixes],
        "payload_bits": 8 * offset,
    }
    return seal(header)


@dataclass
class Description:
    """A header and its streams; ``to_bytes`` / ``from_bytes`` are the container."""

    header: dict[str, Any]
    streams: list[tuple[str, bytes]] = field(default_factory=list)

    # contract ---------------------------------------------------------------------------------------------------
    @staticmethod
    def header_schema() -> dict[str, Any]:
        return header_schema()

    @staticmethod
    def check_header(header: Any) -> None:
        """Validate a header against the schema and the container rules; raises DescriptionError."""
        if not isinstance(header, dict):
            raise DescriptionError("header must be a JSON object")
        errs = _schema_errors(header, header_schema(), "$")
        if errs:
            more = f" (+{len(errs) - 1} more)" if len(errs) > 1 else ""
            raise DescriptionError(f"header violates the schema: {errs[0]}{more}")
        streams = header["streams"]
        names = [s["name"] for s in streams]
        if len(set(names)) != len(names):
            raise DescriptionError("duplicate stream name in header")
        offset = 0
        for s in streams:
            if s["offset"] != offset:
                raise DescriptionError(
                    f"stream {s['name']!r} offset {s['offset']} is not contiguous (expected {offset})"
                )
            offset += s["bytes"]
        if header["payload_bits"] != 8 * offset:
            raise DescriptionError(
                f"payload_bits {header['payload_bits']} is not 8 times the stream bytes ({8 * offset})"
            )
        dom = header["domain"]
        if "shape" in dom and int(np.prod(dom["shape"], dtype=object)) != dom["n_values"]:
            raise DescriptionError(
                f"domain n_values {dom['n_values']} differs from the product of shape {dom['shape']}"
            )
        prev = None
        for p in header["prefixes"]:
            if p["streams"] > len(streams):
                raise DescriptionError(
                    f"prefix level {p['level']} needs {p['streams']} streams but at most {len(streams)} exist"
                )
            if prev is not None:
                if p["level"] <= prev["level"]:
                    raise DescriptionError("prefix levels must strictly increase")
                if p["streams"] < prev["streams"]:
                    raise DescriptionError("prefix streams counts must not decrease")
                if p["bits"] < prev["bits"]:
                    raise DescriptionError("prefix bits must not decrease")
                if p["bound"] > prev["bound"]:
                    raise DescriptionError("prefix bounds must not increase")
            prev = p

    def check_seal(self) -> None:
        """Raise DescriptionError when the header carries a ``crc32`` that is not its own; a header without the
        property (written before contract 1.2.0) passes. Every decoder calls it before it uses the header."""
        header = self.header
        if not isinstance(header, dict) or "crc32" not in header:
            return
        try:
            want = _seal_of(header)
        except (TypeError, ValueError):
            want = None
        if header["crc32"] != want:
            raise DescriptionError("the header fails its crc32 check: it is corrupted")

    def validate(self) -> None:
        self.check_header(self.header)
        self.check_seal()
        entries = self.header["streams"]
        if len(entries) != len(self.streams):
            raise DescriptionError(f"header lists {len(entries)} streams, description holds {len(self.streams)}")
        for e, (name, data) in zip(entries, self.streams):
            if e["name"] != name or e["bytes"] != len(data):
                raise DescriptionError(
                    f"stream {name!r} does not match its header entry (name {e['name']!r}, bytes {e['bytes']})"
                )

    # container --------------------------------------------------------------------------------------------------
    def to_bytes(self) -> bytes:
        self.validate()
        head = _canonical(self.header)
        return MAGIC + struct.pack("<I", len(head)) + head + b"".join(data for _, data in self.streams)

    @classmethod
    def from_bytes(cls, data: bytes) -> "Description":
        data = bytes(data)
        if len(data) < 4 or data[:4] != MAGIC:
            if len(data) < 4:
                raise DescriptionError("container is too short to hold the magic")
            raise DescriptionError(f"bad magic {data[:4]!r}, expected {MAGIC!r}")
        if len(data) < 8:
            raise DescriptionError("container is too short to hold the header length")
        (hl,) = struct.unpack("<I", data[4:8])
        if 8 + hl > len(data):
            raise DescriptionError(f"header length {hl} exceeds the container ({len(data) - 8} bytes after it)")
        raw = data[8 : 8 + hl]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DescriptionError(f"header is not valid UTF-8: {exc}") from exc

        def _no_constant(name: str) -> Any:
            raise DescriptionError(f"header holds the non-finite constant {name}")

        try:
            header = json.loads(text, parse_constant=_no_constant)
        except json.JSONDecodeError as exc:
            raise DescriptionError(f"header is not valid JSON: {exc}") from exc
        cls.check_header(header)
        try:
            canonical = _canonical(header)
        except ValueError as exc:
            raise DescriptionError(f"header holds a number that is not finite: {exc}") from exc
        if canonical != raw:
            raise DescriptionError("header is not in canonical form (sorted keys, compact separators)")
        cls(header).check_seal()
        body = data[8 + hl :]
        need = sum(s["bytes"] for s in header["streams"])
        if len(body) < need:
            raise DescriptionError(f"streams are truncated: header declares {need} bytes, container holds {len(body)}")
        if len(body) > need:
            raise DescriptionError(f"{len(body) - need} trailing bytes after the last stream")
        streams = [(s["name"], body[s["offset"] : s["offset"] + s["bytes"]]) for s in header["streams"]]
        for s, (name, chunk) in zip(header["streams"], streams):
            if "crc32" in s and zlib.crc32(chunk) != s["crc32"]:
                raise DescriptionError(f"stream {name!r} fails its crc32 check: the container is corrupted")
        return cls(header, streams)

    def truncate(self, n_streams: int) -> "Description":
        """A description holding the first ``n_streams`` streams (a copy; this one is unchanged).

        ``payload_bits`` is recomputed and only the prefixes whose stream count is at most ``n_streams`` are kept. The
        result round-trips through ``to_bytes`` and ``from_bytes``; a codec's full ``decode`` of it raises
        DescriptionError for the first missing stream, while ``decode_prefix`` reads what is there.
        """
        n = int(n_streams)
        if isinstance(n_streams, bool) or not 1 <= n <= len(self.streams):
            raise DescriptionError(f"cannot truncate to {n_streams} streams: the description holds {len(self.streams)}")
        self.check_seal()
        header = copy.deepcopy(self.header)
        header["streams"] = header["streams"][:n]
        header["payload_bits"] = 8 * sum(e["bytes"] for e in header["streams"])
        header["prefixes"] = [p for p in header["prefixes"] if p["streams"] <= n]
        return Description(seal(header), list(self.streams[:n]))

    # accessors --------------------------------------------------------------------------------------------------
    def stream(self, name: str) -> bytes:
        for n, data in self.streams:
            if n == name:
                return data
        raise KeyError(f"no stream named {name!r}")

    @property
    def payload_bits(self) -> int:
        return int(self.header["payload_bits"])

    @property
    def bpv(self) -> float:
        """Payload bits per value: the rate of the field, header excluded."""
        return self.payload_bits / self.header["domain"]["n_values"]


def make_description(**kwargs: Any) -> Description:
    """:func:`make_header` plus the streams: returns the Description ready for ``to_bytes``."""
    specs = kwargs["streams"]
    return Description(make_header(**kwargs), [(s.name, s.data) for s in specs])


__all__ = [
    "DescriptionError",
    "Description",
    "StreamSpec",
    "header_schema",
    "make_header",
    "seal",
    "make_description",
    "MAGIC",
]
