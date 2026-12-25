"""Established codecs wrapped in the description container: zstd (lossless reference), SZ3, ZFP and SPERR.

The libraries are optional (extra ``codecs``) and imported when a codec is constructed, never at ``import teselado``.
Every error-bounded wrapper compresses the field, decodes it inside ``encode`` and lets the base class escape any value
still outside eps in the source dtype (the three libraries hold their bound on the smooth test fields: no escapes).
Mesh and point-cloud values are compressed as a 1D array, along ``point_order(domain)`` or in the order they are stored
(``value_order``).
"""
from __future__ import annotations

import importlib
import io
from typing import Any, ClassVar

import numpy as np

from teselado.codecs.base import Codec, register
from teselado.codecs.errors import NotApplicableError
from teselado.description import StreamSpec
from teselado.domain import Domain
from teselado.tree import point_order


def _choice(codec_id: str, params: dict[str, Any], key: str, values: tuple[str, ...]) -> dict[str, Any]:
    """The one parameter of a wrapper, ``values[0]`` by default."""
    value = params.pop(key, values[0])
    if params:
        raise ValueError(f"unknown {codec_id} parameters {sorted(params)}")
    if value not in values:
        raise ValueError(f"{codec_id} {key} must be one of {list(values)}, got {value!r}")
    return {key: value}


def _import(codec_id: str, *modules: str):
    mods = []
    for name in modules:
        try:
            mods.append(importlib.import_module(name))
        except ImportError as exc:
            raise ImportError(
                f"codec {codec_id!r} needs the optional library {name!r}: install the extra with "
                "pip install teselado[codecs]"
            ) from exc
    return mods


class _External(Codec):
    """Shared layout handling: the array handed to the library and the way back."""

    bit_exact_decode = False
    libs: ClassVar[tuple[str, ...]] = ()

    def __init__(self, **params: Any) -> None:
        self._mods = _import(self.id, *self.libs)
        super().__init__(**params)

    @staticmethod
    def _to_array(x: np.ndarray, domain: Domain, value_order: str = "morton") -> np.ndarray:
        if domain.kind in ("grid", "latlon"):
            return np.ascontiguousarray(x)
        flat = x.reshape(-1)
        return np.ascontiguousarray(flat if value_order == "stored" else flat[point_order(domain)])

    @staticmethod
    def _array_shape(domain: Domain) -> tuple[int, ...]:
        return tuple(domain.shape) if domain.kind in ("grid", "latlon") else (domain.n_values,)

    @staticmethod
    def _from_array(a: np.ndarray, domain: Domain, value_order: str = "morton") -> np.ndarray:
        if domain.kind in ("grid", "latlon"):
            return a
        if value_order == "stored":
            return a.reshape(-1)
        out = np.empty(a.size, dtype=a.dtype)
        out[point_order(domain)] = a.reshape(-1)
        return out

    @staticmethod
    def _stream(x: np.ndarray, data: bytes) -> list[StreamSpec]:
        return [StreamSpec("external", "external", "external", int(x.size), bytes(data))]

    @staticmethod
    def _take(streams: dict[str, bytes]) -> bytes:
        if "external" not in streams:
            raise ValueError("the external stream is missing")
        return streams["external"]

    @staticmethod
    def _check_out(a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        if a.shape != shape:
            raise ValueError(f"the library returned shape {a.shape}, expected {shape}")
        return a


@register
class ZstdCodec(_External):
    """The lossless reference: the raw little-endian values in a zstandard frame (rate is 8 x compressed bytes)."""

    id = "zstd"
    libs = ("zstandard",)

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        level = params.pop("level", 19)
        if params:
            raise ValueError(f"unknown zstd parameters {sorted(params)}")
        if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or not 1 <= int(level) <= 22:
            raise ValueError(f"zstd level must be an integer in [1, 22], got {level!r}")
        return {"level": int(level)}

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        (zstd,) = self._mods
        raw = x.astype(x.dtype.newbyteorder("<")).tobytes()
        comp = zstd.ZstdCompressor(level=self._params["level"]).compress(raw)
        return [StreamSpec("lossless", "lossless", "zstd", int(x.size), comp)]

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        (zstd,) = self._mods
        if "lossless" not in streams:
            raise ValueError("the lossless stream is missing")
        size = domain.n_values * dtype.itemsize
        try:
            raw = zstd.ZstdDecompressor().decompress(streams["lossless"], max_output_size=size)
        except zstd.ZstdError as exc:
            raise ValueError(f"corrupt zstd frame: {exc}") from exc
        if len(raw) != size:
            raise ValueError(f"the zstd frame holds {len(raw)} bytes, expected {size}")
        a = np.frombuffer(raw, dtype=dtype.newbyteorder("<")).astype(dtype)
        return a.reshape(self._array_shape(domain) if domain.shape is not None else (-1,))


@register
class Sz3Codec(_External):
    """SZ3 in absolute-error mode at eps. ``value_order`` is the order in which the values of a mesh or a point cloud
    are given to the library: ``"morton"`` (default) or ``"stored"``, their own; a grid has one order."""

    id = "sz3"
    libs = ("pysz",)

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        return _choice(cls.id, params, "value_order", ("morton", "stored"))

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        (pysz,) = self._mods
        cfg = pysz.szConfig()
        cfg.errorBoundMode = pysz.szErrorBoundMode.ABS
        cfg.absErrorBound = eps
        comp, _ = pysz.sz.compress(self._to_array(x, domain, self._params["value_order"]), cfg)
        return self._stream(x, np.asarray(comp, dtype=np.uint8).tobytes())

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        (pysz,) = self._mods
        data = np.frombuffer(self._take(streams), dtype=np.uint8).copy()
        shape = self._array_shape(domain)
        try:
            a, _ = pysz.sz.decompress(data, dtype.type, shape)
        except Exception as exc:  # the library raises its own types on a corrupt stream
            raise ValueError(f"SZ3 cannot decode the stream: {exc}") from exc
        return self._from_array(self._check_out(np.asarray(a), shape), domain, params["value_order"])


@register
class ZfpCodec(_External):
    """ZFP in fixed-accuracy mode, tolerance eps (the mode is conservative: the measured error is below eps).
    ``value_order`` as in :class:`Sz3Codec`."""

    id = "zfp"
    libs = ("zfpy",)

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        return _choice(cls.id, params, "value_order", ("morton", "stored"))

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        (zfpy,) = self._mods
        a = self._to_array(x, domain, self._params["value_order"])
        return self._stream(x, zfpy.compress_numpy(a, tolerance=eps))

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        (zfpy,) = self._mods
        shape = self._array_shape(domain)
        try:
            a = np.asarray(zfpy.decompress_numpy(self._take(streams)))
        except Exception as exc:
            raise ValueError(f"ZFP cannot decode the stream: {exc}") from exc
        if a.dtype != dtype:
            raise ValueError(f"the ZFP stream holds {a.dtype}, expected {dtype}")
        return self._from_array(self._check_out(a, shape), domain, params["value_order"])


@register
class SperrCodec(_External):
    """SPERR in point-wise absolute mode at eps, through the HDF5 filter (one chunk, an in-memory file).

    The library refuses (and can crash on) 1D arrays and arrays with an axis of size 1; those are NotApplicable.
    The filter reads the sides of a chunk fastest first, the reverse of HDF5 and numpy, unless it is told otherwise:
    ``side_order="array"`` (default) gives it the sides of the array. ``"reversed"`` is what releases up to 0.1.5
    wrote, a scrambled field when the sides differ, kept so that their descriptions decode.
    """

    id = "sperr"
    libs = ("h5py", "hdf5plugin")

    @classmethod
    def _validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        return _choice(cls.id, params, "side_order", ("array", "reversed"))

    def _check_shape(self, domain: Domain) -> tuple[int, ...]:
        shape = self._array_shape(domain)
        if len(shape) < 2:
            raise NotApplicableError("sperr needs a 2D or 3D array: a 1D array (or a mesh or point cloud) is refused")
        if min(shape) < 2:
            raise NotApplicableError(f"sperr needs every axis to have at least 2 values, got shape {shape}")
        return shape

    def _encode(self, x: np.ndarray, domain: Domain, eps: float) -> list[StreamSpec]:
        h5py, plugin = self._mods
        self._check_shape(domain)
        a = self._to_array(x, domain)
        with h5py.File(io.BytesIO(), "w") as f:
            sperr = plugin.Sperr(absolute=eps, swap=self._params["side_order"] == "array")
            ds = f.create_dataset("d", data=a, chunks=a.shape, **sperr)
            f.flush()
            _, chunk = ds.id.read_direct_chunk((0,) * a.ndim)
        return self._stream(x, chunk)

    def _decode(self, streams, domain: Domain, eps: float, dtype: np.dtype, params) -> np.ndarray:
        h5py, plugin = self._mods
        shape = self._check_shape(domain)
        data = self._take(streams)
        try:
            with h5py.File(io.BytesIO(), "w") as f:
                sperr = plugin.Sperr(absolute=eps, swap=params["side_order"] == "array")
                ds = f.create_dataset("d", shape=shape, dtype=dtype, chunks=shape, **sperr)
                ds.id.write_direct_chunk((0,) * len(shape), data)
                a = ds[...]
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"SPERR cannot decode the stream: {exc}") from exc
        return self._from_array(self._check_out(np.asarray(a), shape), domain)
