"""The codec protocol, the registry, the escape coder and the shared verify-and-escape step."""
from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from teselado.description import Description, DescriptionError, StreamSpec, make_description
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints, get_varint, put_varint
from teselado.quantize import verify_bound
from teselado.residual_coding import decode_codes, encode_codes, header_params, read_params, scan_layout

_REGISTRY: dict[str, type["Codec"]] = {}


def check_input(values, domain: Domain, eps: float) -> np.ndarray:
    """Validate a field against its domain and bound and return it as a C-contiguous float32 or float64 array.

    Raises ValueError for a bad eps, a dtype other than float32 or float64, a shape that is not the domain's, and for
    non-finite values (naming the first bad index).
    """
    e = float(eps)
    if not np.isfinite(e) or e <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    x = np.asarray(values)
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError(f"values must be float32 or float64, got {x.dtype}")
    want = domain.shape if domain.shape is not None else (domain.n_values,)
    if x.shape != tuple(want):
        raise ValueError(f"values have shape {x.shape} but the domain has shape {tuple(want)}")
    finite = np.isfinite(x)
    if not finite.all():
        first = int(np.argmin(finite.reshape(-1)))
        where = np.unravel_index(first, x.shape) if x.ndim > 1 else first
        shown = tuple(int(i) for i in where) if x.ndim > 1 else int(where)
        raise ValueError(f"non-finite value ({x.reshape(-1)[first]}) at index {shown}")
    return np.ascontiguousarray(x)


class EscapeCoder:
    """Stores the values a codec could not hold within eps: delta-coded indices (ANS) and exact source values.

    Layout: varint n, varint length of the index block, the index block (``encode_ints`` of the first index and the
    gaps), then the n values as raw little-endian of the source dtype. No escapes: zero bytes.
    """

    @staticmethod
    def encode(indices, values) -> bytes:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        vals = np.asarray(values).reshape(-1)
        if idx.size != vals.size:
            raise ValueError("escape indices and values differ in length")
        if idx.size == 0:
            return b""
        if np.any(np.diff(idx) <= 0) or idx[0] < 0:
            raise ValueError("escape indices must be strictly increasing and non-negative")
        block = encode_ints(np.diff(idx, prepend=0))
        out = bytearray()
        put_varint(out, int(idx.size))
        put_varint(out, len(block))
        out += block
        out += vals.astype(vals.dtype.newbyteorder("<")).tobytes()
        return bytes(out)

    @staticmethod
    def decode(data: bytes, dtype) -> tuple[np.ndarray, np.ndarray]:
        dt = np.dtype(dtype).newbyteorder("<")
        if len(data) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.dtype(dtype))
        n, pos = get_varint(data, 0)
        blen, pos = get_varint(data, pos)
        if n == 0 or pos + blen + n * dt.itemsize != len(data):
            raise ValueError("escape stream length does not match its counts")
        idx = np.cumsum(decode_ints(data[pos : pos + blen], n))
        vals = np.frombuffer(data, dtype=dt, offset=pos + blen, count=n).astype(np.dtype(dtype))
        return idx.astype(np.int64), vals


class Codec(ABC):
    """An error-bounded codec: ``encode`` returns a Description whose decode is within eps of the source everywhere.

    Subclasses define ``id``, ``_encode`` (the streams of the main payload) and ``_decode`` (the reconstruction from
    those streams); the base class owns input checks, the verify-and-escape step, the header and the domain check.
    """

    id: ClassVar[str]
    supports_conservation: ClassVar[bool] = False
    # True when the reconstruction of every value the codec does not escape is exactly ``2 e * rint(x / (2 e))`` for
    # the bound ``e`` it was given: the certified recovery may then shift that grid per region (``offsets``).
    value_grid: ClassVar[bool] = False
    # True when the reconstruction of every value the codec does not escape is exactly ``cast(p + 2 e q)``, with p a
    # prediction the decoder rebuilds independently of the int64 codes q of its residual and e the bound it was given.
    residual_grid: ClassVar[bool] = False

    def __init__(self, **params: Any) -> None:
        self._params = self._validate_params(dict(params))

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        if params:
            raise ValueError(f"codec {cls.id!r} takes no parameters, got {sorted(params)}")
        return {}

    @property
    def params(self) -> dict[str, Any]:
        return dict(self._params)

    @abstractmethod
    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        """The streams of the main payload for a validated field (never the escapes stream)."""

    @abstractmethod
    def _decode(
        self, streams: dict[str, bytes], domain: Domain, eps: float, dtype: np.dtype, params: dict[str, Any]
    ) -> np.ndarray:
        """Reconstruct the field (dtype ``dtype``, the domain's shape) from the main-payload streams."""

    def encode(
        self,
        values,
        domain: Domain,
        eps: float,
        *,
        eps_rel: float | None = None,
        value_range: tuple[float, float] | None = None,
        conservation: dict[str, Any] | None = None,
    ) -> Description:
        x = check_input(values, domain, eps)
        eps = float(eps)
        if conservation is not None and not self.supports_conservation:
            raise ValueError(f"codec {self.id!r} does not certify conservation; pass conservation=None")
        specs = self._encode(x, domain, eps)
        decoded = self._decode({s.name: s.data for s in specs}, domain, eps, x.dtype, self._params)
        bad = verify_bound(x, decoded, eps)
        escapes = EscapeCoder.encode(bad, x.reshape(-1)[bad])
        specs = list(specs) + [StreamSpec("escapes", "escapes", "raw", int(bad.size), escapes)]
        lo, hi = float(x.min()), float(x.max())
        if eps_rel is None and value_range is not None:
            span = float(value_range[1]) - float(value_range[0])
            if span > 0:
                eps_rel = eps / span
        return make_description(
            codec_id=self.id,
            params=header_params(self._params),
            domain=domain,
            dtype=x.dtype.name,
            value_min=lo,
            value_max=hi,
            eps=eps,
            eps_rel=eps_rel,
            conservation=conservation,
            streams=specs,
        )

    def decode(self, description: Description, domain: Domain) -> np.ndarray:
        description.check_seal()
        h = description.header
        if h["codec"]["id"] != self.id:
            raise DescriptionError(f"codec mismatch: description is {h['codec']['id']!r}, this codec is {self.id!r}")
        if h["domain"]["sha256"] != domain.sha256():
            raise DescriptionError("domain mismatch: the description was written on a different domain (hash differs)")
        dtype = np.dtype(h["value"]["dtype"])
        eps = float(h["bound"]["eps"])
        streams = dict(description.streams)
        try:
            params = type(self)._validate_params(read_params(self.id, h["codec"]["params"]))
            out = self._decode({k: v for k, v in streams.items() if k != "escapes"}, domain, eps, dtype, params)
            idx, vals = EscapeCoder.decode(streams.get("escapes", b""), dtype)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        flat = np.array(out, dtype=dtype).reshape(-1)
        if idx.size:
            if idx.max() >= flat.size:
                raise DescriptionError("an escape index lies outside the domain")
            flat[idx] = vals
        want = domain.shape if domain.shape is not None else (domain.n_values,)
        return flat.reshape(want)

    # device of a learned codec -------------------------------------------------------------------------------------
    def _on_device(self, device):
        """While decoding on ``device``; a codec without a network has nothing to move."""
        return contextlib.nullcontext()

    def _device_kwargs(self, device) -> dict[str, Any]:
        """What :meth:`decode` and :meth:`decode_prefix` take to decode on ``device``: nothing without a network."""
        return {}

    # residual grid ------------------------------------------------------------------------------------------------
    def _need_grid(self) -> None:
        if not self.residual_grid:
            raise ValueError(
                f"codec {self.id!r} has no residual grid: its reconstruction is not a prediction plus uniform codes"
            )

    def residual_parts(self, description: Description, domain: Domain) -> tuple[np.ndarray, np.ndarray]:
        """``(p, q)`` of a description: the prediction (float64, flat) and the residual codes (int64, flat, in value
        order). Every value that is not escaped decodes to ``cast(p + 2 eps q)``."""
        self._need_grid()
        description.check_seal()
        h = description.header
        if h["codec"]["id"] != self.id:
            raise DescriptionError(f"codec mismatch: description is {h['codec']['id']!r}, this codec is {self.id!r}")
        if h["domain"]["sha256"] != domain.sha256():
            raise DescriptionError("domain mismatch: the description was written on a different domain (hash differs)")
        eps = float(h["bound"]["eps"])
        streams = {k: v for k, v in description.streams if k != "escapes"}
        try:
            params = type(self)._validate_params(read_params(self.id, h["codec"]["params"]))
            p = self._prediction(streams, domain, eps, params)
            q = self._codes(streams, domain, eps)
        except DescriptionError:
            raise
        except ValueError as exc:
            raise DescriptionError(f"cannot decode the streams: {exc}") from exc
        return np.asarray(p, dtype=np.float64).reshape(-1), np.asarray(q, dtype=np.int64).reshape(-1)

    @property
    def residual_mode(self) -> str:
        """``"plain"`` or ``"adaptive"``: how this codec's encoder codes the integers of its residual. A decoder never
        needs it, the payload says its own form."""
        return self._params.get("residual_coding", "plain")

    def residual_stream(self, q, domain: Domain) -> StreamSpec:
        """The ``residual`` stream of the codes ``q`` (flat, in value order)."""
        self._need_grid()
        codes = np.asarray(q, dtype=np.int64).reshape(-1)
        coder, data = encode_codes(codes, scan_layout(domain), differences=False, mode=self.residual_mode)
        return StreamSpec("residual", "residual", coder, int(codes.size), data)

    def residual_layout(self, domain: Domain):
        """None when the entropy coder sees the codes themselves, else ``(shape, permutation or None)``: it may see the
        differences of the codes, permuted, along every axis of the shape."""
        self._need_grid()
        return scan_layout(domain) if self.residual_mode == "adaptive" else None

    def _prediction(
        self, streams: dict[str, bytes], domain: Domain, eps: float, params: dict[str, Any]
    ) -> np.ndarray:
        """The prediction the decoder rebuilds before the residual (float64); a codec with a residual grid has it."""
        raise NotImplementedError

    def _codes(self, streams: dict[str, bytes], domain: Domain, eps: float) -> np.ndarray:
        if "residual" not in streams:
            raise ValueError("the residual stream is missing")
        return decode_codes(streams["residual"], scan_layout(domain), differences=False)

    def decode_prefix(self, description: Description, domain: Domain, level: int) -> np.ndarray:
        """The field decoded from the leading streams of ``prefixes[level]``; a codec without prefixes refuses."""
        description.check_seal()
        raise DescriptionError(f"codec {self.id} is not progressive")


def register(cls: type[Codec]) -> type[Codec]:
    """Add a codec class to the registry under its ``id``; usable as a decorator."""
    cid = getattr(cls, "id", None)
    if not isinstance(cid, str) or not cid:
        raise ValueError("a codec class needs a string id")
    old = _REGISTRY.get(cid)
    if old is not None and (old.__module__, old.__qualname__) != (cls.__module__, cls.__qualname__):
        raise ValueError(f"codec id {cid!r} is already registered by {old.__qualname__}")
    _REGISTRY[cid] = cls
    return cls


def get(codec_id: str, **params: Any) -> Codec:
    """An instance of the registered codec ``codec_id`` with the given parameters."""
    try:
        cls = _REGISTRY[codec_id]
    except KeyError:
        raise KeyError(f"unknown codec {codec_id!r}; available: {available()}") from None
    return cls(**params)


def available() -> list[str]:
    return sorted(_REGISTRY)
