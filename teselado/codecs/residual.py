"""The shared pieces of the patch codecs: the error-bounded residual step, patch geometry, patch means and the
trainable-state mixin.

``code_residual`` and ``decode_residual`` are the step every patch codec ends with: the decoder reproduces a
prediction ``p`` from what the description holds, the residual ``u - p`` is dual-quantized at eps, and whatever the
float32 cast or rounding still leaves outside eps goes to the escape stream of the base class.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from teselado.codecs.errors import NotApplicableError
from teselado.description import DescriptionError, StreamSpec
from teselado.domain import Domain
from teselado.entropy import decode_ints, encode_ints
from teselado.quantize import dequantize, dual_quantize
from teselado.residual_coding import decode_codes, encode_codes


# residual ---------------------------------------------------------------------------------------------------------
def residual_codes(u, p, eps: float) -> np.ndarray:
    """The integers :func:`code_residual` entropy codes: dual-quantized ``u - p`` (int64, flat, C order)."""
    a = np.asarray(u, dtype=np.float64)
    b = np.asarray(p, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"field shape {a.shape} and prediction shape {b.shape} differ")
    return dual_quantize(a - b, eps).reshape(-1)


def code_residual(u, p, eps: float, layout=None, mode: str = "plain") -> list[StreamSpec]:
    """The ``residual`` stream of the dual-quantized difference ``u - p`` (any shape, its codes in C order). ``layout``
    is the domain's scan layout (:func:`teselado.residual_coding.scan_layout`; None: one axis), ``mode`` the codec's
    ``residual_coding``."""
    codes = residual_codes(u, p, eps)
    coder, data = encode_codes(codes, layout or ((codes.size,), None), differences=False, mode=mode)
    return [StreamSpec("residual", "residual", coder, int(codes.size), data)]


def decode_residual(p, streams: dict[str, bytes], eps: float, layout=None) -> np.ndarray:
    """``p + dequantize(codes)`` in float64, the codes read from ``streams["residual"]``."""
    if "residual" not in streams:
        raise ValueError("the residual stream is missing")
    base = np.asarray(p, dtype=np.float64)
    codes = decode_codes(streams["residual"], layout or ((base.size,), None), differences=False).reshape(base.shape)
    return base + dequantize(codes, eps)


# patch geometry ---------------------------------------------------------------------------------------------------
def patch_grid(shape, patch: int) -> tuple[int, ...]:
    """The number of patches along each axis (the last ones may be partial)."""
    return tuple(-(-int(n) // patch) for n in shape)


def _interleave(d: int) -> list[int]:
    return [a for i in range(d) for a in (i, d + i)]


def extract_patches(x, patch: int) -> np.ndarray:
    """All ``patch**d`` blocks with stride ``patch``, zero-padded at the edges, shape (n_patches, patch**d), float64.

    Patches are in C order of the patch grid, values inside a patch in C order.
    """
    a = np.asarray(x, dtype=np.float64)
    d = a.ndim
    grid = patch_grid(a.shape, patch)
    padded = np.pad(a, [(0, g * patch - n) for g, n in zip(grid, a.shape)])
    split = padded.reshape([s for g in grid for s in (g, patch)])
    blocks = split.transpose([2 * i for i in range(d)] + [2 * i + 1 for i in range(d)])
    return np.ascontiguousarray(blocks.reshape(int(np.prod(grid)), patch**d))


def assemble_patches(patches, shape, patch: int) -> np.ndarray:
    """Inverse of :func:`extract_patches`: the padded cells are dropped."""
    shape = tuple(int(n) for n in shape)
    d = len(shape)
    grid = patch_grid(shape, patch)
    blocks = np.asarray(patches, dtype=np.float64).reshape(grid + (patch,) * d)
    merged = blocks.transpose(_interleave(d)).reshape([g * patch for g in grid])
    return np.ascontiguousarray(merged[tuple(slice(0, n) for n in shape)])


def encode_means(means, grid: tuple[int, ...], eps: float) -> tuple[bytes, np.ndarray]:
    """Patch means by dual quantization at eps and the Lorenzo difference over the patch grid.

    Returns the ans-static stream and the decoded means (float64, flat), identical to what :func:`decode_means` gives.
    """
    q = dual_quantize(means, eps).reshape(grid)
    r = q
    for axis in range(r.ndim):
        r = np.diff(r, axis=axis, prepend=0)
    return encode_ints(r.reshape(-1)), dequantize(q, eps).reshape(-1)


def decode_means(data: bytes, grid: tuple[int, ...], eps: float) -> np.ndarray:
    r = decode_ints(data, int(np.prod(grid))).reshape(grid)
    for axis in range(r.ndim):
        r = np.cumsum(r, axis=axis, dtype=np.int64)
    return dequantize(r, eps).reshape(-1)


def check_patch_param(params: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    v = params.pop(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not low <= int(v) <= high:
        raise ValueError(f"parameter {key!r} must be an integer in [{low}, {high}], got {v!r}")
    return int(v)


# trainable state --------------------------------------------------------------------------------------------------
_MAGIC = b"TSLSTATE1\n"


class TrainableMixin:
    """A codec whose decoder needs shared state fitted on training fields (a basis, a codebook).

    The subclass defines ``_fit_state(patches, seed)`` returning the arrays of the state, ``_state_meta()`` returning
    the parameters the state depends on, and uses ``_need_state`` in encode and decode. The state file is a canonical
    byte string (magic, JSON header, raw little-endian arrays) so that its SHA-256 is the ``state_sha256`` written in
    every header and checked at decode.
    """

    trainable: ClassVar[bool] = True
    id: ClassVar[str]
    _STATE_KEYS: ClassVar[tuple[str, ...]] = ()

    def __init__(self, **params: Any) -> None:
        if "state_sha256" in params:
            raise ValueError("state_sha256 is written by fit and load_state, it is not a parameter")
        self._state: dict[str, np.ndarray] | None = None
        self._meta: dict[str, Any] = {}
        self._blob: bytes = b""
        super().__init__(**params)  # type: ignore[call-arg]

    # parameter helpers ----------------------------------------------------------------------------------------
    @staticmethod
    def _pop_state_sha(params: dict[str, Any]) -> str | None:
        sha = params.pop("state_sha256", None)
        if sha is not None and not (isinstance(sha, str) and len(sha) == 64 and set(sha) <= set("0123456789abcdef")):
            raise ValueError(f"state_sha256 must be 64 lowercase hex digits, got {sha!r}")
        return sha

    # applicability and state ------------------------------------------------------------------------------------
    def _check_domain(self, domain: Domain) -> int:
        if domain.kind not in ("grid", "latlon"):
            raise NotApplicableError(
                f"{self.id} codes patches of a regular array: it does not apply to a {domain.kind} "
                "(no patches on a mesh or a point cloud)"
            )
        return len(domain.shape)

    def _need_state(self, domain: Domain, params: dict[str, Any] | None = None) -> None:
        nd = self._check_domain(domain)
        if self._state is None:
            raise RuntimeError(f"{self.id} has no state: call fit(...) or load_state(path) first")
        if self._meta["ndim"] != nd:
            raise NotApplicableError(
                f"the {self.id} state was fitted for {self._meta['ndim']}D fields, the domain has {nd} dimensions"
            )
        if params is not None:
            want = params.get("state_sha256")
            if want != self.state_sha256:
                raise DescriptionError(
                    f"the description was written with state {want} but the loaded state is {self.state_sha256}"
                )

    @property
    def state_sha256(self) -> str | None:
        return None if self._state is None else hashlib.sha256(self._blob).hexdigest()

    @property
    def state_bytes(self) -> int:
        return len(self._blob)

    def _set_state(self, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        names = sorted(arrays)
        arrs = {k: np.ascontiguousarray(arrays[k], dtype=np.float64) for k in names}
        head = json.dumps(
            {"codec": self.id, "meta": meta, "arrays": [{"name": k, "shape": list(arrs[k].shape)} for k in names]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        body = b"".join(arrs[k].astype("<f8").tobytes() for k in names)
        self._blob = _MAGIC + struct.pack("<I", len(head)) + head + body
        self._state = arrs
        self._meta = meta
        self._params["state_sha256"] = hashlib.sha256(self._blob).hexdigest()

    def _state_meta(self) -> dict[str, Any]:
        return {}

    def _fit_state(self, patches: np.ndarray, seed: int) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def fit(self, samples, domain: Domain, *, seed: int = 0, max_patches: int = 200_000):
        """Fit the state on training fields of ``domain``'s shape (patches drawn with ``seed``); returns self."""
        nd = self._check_domain(domain)
        if int(max_patches) < 1:
            raise ValueError("max_patches must be positive")
        patch = self._params["patch"]
        blocks = []
        for i, s in enumerate(samples):
            a = np.asarray(s, dtype=np.float64)
            if a.shape != tuple(domain.shape):
                raise ValueError(f"training field {i} has shape {a.shape}, the domain has {tuple(domain.shape)}")
            if not np.isfinite(a).all():
                raise ValueError(f"training field {i} has non-finite values")
            blocks.append(extract_patches(a, patch))
        if not blocks:
            raise ValueError("fit needs at least one training field")
        patches = np.concatenate(blocks, axis=0)
        if patches.shape[0] > max_patches:
            keep = np.sort(np.random.default_rng(seed).choice(patches.shape[0], int(max_patches), replace=False))
            patches = patches[keep]
        arrays = self._fit_state(patches, int(seed))
        self._set_state({"ndim": nd, "patch": patch, **self._state_meta()}, arrays)
        return self

    def save_state(self, path) -> None:
        if self._state is None:
            raise RuntimeError(f"{self.id} has no state to save")
        Path(path).write_bytes(self._blob)

    def load_state(self, path) -> None:
        blob = Path(path).read_bytes()
        try:
            if not blob.startswith(_MAGIC):
                raise ValueError("not a teselado codec state file")
            pos = len(_MAGIC)
            (hlen,) = struct.unpack_from("<I", blob, pos)
            pos += 4
            head = json.loads(blob[pos : pos + hlen].decode())
            pos += hlen
            arrays: dict[str, np.ndarray] = {}
            for ent in head["arrays"]:
                shape = tuple(int(n) for n in ent["shape"])
                n = int(np.prod(shape)) * 8
                arrays[ent["name"]] = np.frombuffer(blob[pos : pos + n], dtype="<f8").astype(np.float64).reshape(shape)
                pos += n
            if pos != len(blob):
                raise ValueError("state file has trailing bytes")
            meta = head["meta"]
            who = head["codec"]
        except (ValueError, KeyError, struct.error, UnicodeDecodeError) as exc:
            raise ValueError(f"cannot read the state file: {exc}") from exc
        if who != self.id:
            raise ValueError(f"the state file belongs to codec {who!r}, not {self.id!r}")
        for k, v in {"patch": self._params["patch"], **self._state_meta()}.items():
            if meta.get(k) != v:
                raise ValueError(f"the state was fitted with {k}={meta.get(k)!r}, this codec has {k}={v!r}")
        self._set_state(meta, arrays)
        if self._blob != blob:
            raise ValueError("the state file is not in canonical form")


__all__ = [
    "TrainableMixin", "assemble_patches", "check_patch_param", "code_residual", "decode_means", "decode_residual",
    "encode_means", "extract_patches", "patch_grid", "residual_codes",
]
