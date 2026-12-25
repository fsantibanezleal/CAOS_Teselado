"""The shared base of the learned codecs: state held as a torch module, saved in the canonical state format of the
patch codecs (so ``state_sha256`` is the hash written in every header), applicability and the training hooks."""
from __future__ import annotations

import contextlib
import json
import struct
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from teselado.codecs.base import Codec
from teselado.codecs.errors import NotApplicableError
from teselado.codecs.residual import _MAGIC, TrainableMixin
from teselado.description import Description
from teselado.domain import Domain
from teselado.learned.nets import float64_copy
from teselado.residual_coding import read_params

PRECISIONS = ("double", "single")


def pop_precision(params: dict[str, Any]) -> dict[str, str]:
    """Pop and check ``decoder_precision``, the precision of the passes from the symbols to the prediction."""
    value = params.pop("decoder_precision", "double")
    if not isinstance(value, str) or value not in PRECISIONS:
        raise ValueError(f"decoder_precision must be one of {PRECISIONS}, got {value!r}")
    return {"decoder_precision": value}


def _dtype_name(t: torch.Tensor) -> str:
    return str(t.dtype).removeprefix("torch.")


def parse_state(blob: bytes) -> tuple[str, dict[str, Any], dict[str, np.ndarray]]:
    """(codec id, meta, arrays) of a canonical state file; raises ValueError for anything else."""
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
        return head["codec"], head["meta"], arrays
    except (ValueError, KeyError, struct.error, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read the state file: {exc}") from exc


class DomainCache:
    """A bounded least-recently-used cache of per-domain structures (trees, tessellations), keyed by the domain's
    ``sha256()`` plus the parameters that shape the structure; it never holds more than ``maxsize`` entries."""

    def __init__(self, maxsize: int = 64) -> None:
        self.maxsize = int(maxsize)
        self._base: int | None = None  # the bound to return to after reserve()
        self._items: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any, build: Callable[[], Any]) -> Any:
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        value = build()
        self._items[key] = value
        while len(self._items) > self.maxsize:
            self._items.popitem(last=False)
        return value

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def reserve(self, n: int) -> None:
        """Raise the bound to at least ``n`` entries (never lowers it) until :meth:`restore`."""
        if self._base is None:
            self._base = self.maxsize
        self.maxsize = max(self.maxsize, int(n))

    def restore(self) -> None:
        """Return to the bound before :meth:`reserve` and drop the least recently used entries beyond it."""
        if self._base is not None:
            self.maxsize, self._base = self._base, None
        while len(self._items) > self.maxsize:
            self._items.popitem(last=False)


class LearnedCodec(TrainableMixin, Codec):
    """A codec whose prediction comes from a network trained with :func:`teselado.learned.fit`.

    The state is the network's ``state_dict`` plus the case's training range (lo, hi), stored as float64 arrays of the
    exact float32 values, so that save and load are bit-exact and the hash covers architecture, range and weights.
    Rate counts only the payload streams: the weights are the shared decoder state (the matrix reports them as
    ``model_bytes``).

    Parameter of every learned codec: ``decoder_precision``, ``"double"`` (default) or ``"single"``, the precision of
    the network from the symbols to the prediction. It is no part of the state. A header records ``"double"``; a header
    without the key was written in single precision and is read so, whatever the reading instance holds. In double
    precision another processor rounds far below the decoder tolerance; in single precision it may differ by more.
    ``bit_exact_decode`` stays False: equality across machines is measured, not proven.
    """

    bit_exact_decode = False
    KINDS: ClassVar[tuple[str, ...]] = ("grid", "latlon")
    default_batch: ClassVar[int] = 16
    # True when the training hooks take one domain per field (a list of domains in the ``domain`` argument)
    multi_domain: ClassVar[bool] = False
    # :meth:`variant`: the parameters it does not copy, and whether it refuses a change of architecture
    _VARIANT_DROP: ClassVar[tuple[str, ...]] = ()
    _VARIANT_SAME_ARCH: ClassVar[bool] = True

    def __init__(self, **params: Any) -> None:
        self._module: torch.nn.Module | None = None
        self._lo = 0.0
        self._hi = 1.0
        self.training_record: dict[str, Any] | None = None
        self._device = "cpu"  # where the decoder half runs, set for the length of a decode (_on_device)
        self._copies: dict[str, torch.nn.Module] = {}  # float64 copies of the installed network by device
        super().__init__(**params)

    # parameters ---------------------------------------------------------------------------------------------------
    def arch_params(self) -> dict[str, Any]:
        """The architecture parameters: everything in ``params`` but the state hash, ``residual_coding`` (an
        encode-time choice) and ``decoder_precision``, none of which is part of the state."""
        skip = ("state_sha256", "residual_coding", "decoder_precision")
        return {k: v for k, v in self._params.items() if k not in skip}

    def variant(self, **changes: Any) -> "LearnedCodec":
        """A codec with other encode-time parameters over the same state (``residual_coding``, ``decoder_precision``);
        ValueError for a change of an architecture parameter."""
        params = {k: v for k, v in self._params.items() if k not in ("state_sha256", *self._VARIANT_DROP)}
        params.update(changes)
        new = type(self)(**params)
        if self._VARIANT_SAME_ARCH:
            mine, theirs = self.arch_params(), new.arch_params()
            moved = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
            if moved:
                raise ValueError(f"a variant cannot change the architecture parameters {moved} of the state")
        if self._state is not None:
            new._module, new._lo, new._hi, new._copies = self._module, self._lo, self._hi, self._copies
            new._set_state(self._meta, self._state)
            new.training_record = self.training_record
        return new

    def _build_module(self) -> torch.nn.Module:
        raise NotImplementedError

    # applicability ------------------------------------------------------------------------------------------------
    def _check_domain(self, domain: Domain) -> int:
        if domain.kind not in self.KINDS:
            raise NotApplicableError(
                f"{self.id} codes patches of a regular 2D array: it does not apply to a {domain.kind} "
                "(no patches on a mesh or a point cloud)"
            )
        if domain.shape is not None and len(domain.shape) != 2:
            raise NotApplicableError(
                f"{self.id} is a 2D tokenizer: it does not apply to a {len(domain.shape)}D grid (no learned "
                "tokenizers in 1D or 3D)"
            )
        if domain.shape is None and domain.coords.shape[1] != 2:
            raise NotApplicableError(f"{self.id} needs 2D coordinates, the {domain.kind} has {domain.coords.shape[1]}")
        return 2

    # state --------------------------------------------------------------------------------------------------------
    def _install(self, module: torch.nn.Module, lo: float, hi: float) -> None:
        module = module.to("cpu").eval()
        sd = module.state_dict()
        arrays = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in sd.items()}
        meta = {
            "ndim": 2, "arch": self.arch_params(), "lo": float(lo), "hi": float(hi),
            "dtypes": {k: _dtype_name(v) for k, v in sd.items()},
        }
        self._set_state(meta, arrays)
        self._module, self._lo, self._hi = module, float(lo), float(hi)
        self._copies = {}

    def init_untrained(self, lo: float = -1.0, hi: float = 1.0, seed: int = 0):
        """Install a freshly initialised network as the state: the bound still holds (the residual carries
        everything), the rate is that of an untrained predictor. Returns self."""
        if not float(hi) > float(lo):
            raise ValueError(f"hi must exceed lo, got lo={lo}, hi={hi}")
        torch.manual_seed(int(seed))
        self._install(self._build_module(), lo, hi)
        self.training_record = None
        return self

    def load_state(self, path) -> None:
        blob = Path(path).read_bytes()
        who, meta, arrays = parse_state(blob)
        if who != self.id:
            raise ValueError(f"the state file belongs to codec {who!r}, not {self.id!r}")
        mine, theirs = self.arch_params(), meta.get("arch", {})
        for k in sorted(set(mine) | set(theirs)):
            if json.dumps(mine.get(k)) != json.dumps(theirs.get(k)):
                raise ValueError(f"the state was fitted with {k}={theirs.get(k)!r}, this codec has {k}={mine.get(k)!r}")
        module = self._build_module()
        try:
            module.load_state_dict(
                {k: torch.from_numpy(a.copy()).to(getattr(torch, meta["dtypes"][k])) for k, a in arrays.items()}
            )
        except (RuntimeError, KeyError) as exc:
            raise ValueError(f"the state file does not fit the {self.id} network: {exc}") from exc
        self._install(module, meta["lo"], meta["hi"])
        self.training_record = None
        if self._blob != blob:
            raise ValueError("the state file is not in canonical form")

    @property
    def lo_hi(self) -> tuple[float, float]:
        return self._lo, self._hi

    def _need_module(self, domain: Domain, params: dict[str, Any] | None = None) -> torch.nn.Module:
        self._need_state(domain, params)
        assert self._module is not None
        return self._module

    # decoding -----------------------------------------------------------------------------------------------------
    def _decoder(self, params: dict[str, Any]) -> torch.nn.Module:
        """The network a decode under ``params`` uses, from the symbols to the prediction: the installed module in
        single precision, its float64 copy (built once per installed state, shared by variants) in double."""
        assert self._module is not None
        if params["decoder_precision"] == "single":
            return self._module
        if self._device not in self._copies:
            self._copies[self._device] = float64_copy(self._module).to(self._device)
        return self._copies[self._device]

    @staticmethod
    def _check_device(device, params: dict[str, Any]) -> None:
        """ValueError when a description with these (read) parameters cannot be decoded on ``device``."""
        if str(device) == "cpu":
            return
        if params.get("decoder_precision") == "single":
            raise ValueError(
                f"device {str(device)!r}: the description was written in single precision, whose values a graphics "
                "card does not reproduce; decode it on 'cpu'"
            )
        from teselado.learned.project import check_device

        check_device(device)

    @contextlib.contextmanager
    def _on_device(self, device):
        before, self._device = self._device, str(device)
        try:
            yield
        finally:
            self._device = before

    def _device_kwargs(self, device) -> dict[str, Any]:
        return {} if str(device) == "cpu" else {"device": device}

    def _check_description_device(self, description: Description, device) -> None:
        if description.header["codec"]["id"] == self.id:  # another codec's description is refused by the decode
            self._check_device(device, read_params(self.id, description.header["codec"]["params"]))

    def decode(self, description: Description, domain: Domain, *, device: str = "cpu") -> np.ndarray:
        """Decode; ``device`` (``"cpu"`` or ``"cuda"``) is where the network runs from the symbols to the prediction.

        A graphics card decodes a description written in double precision; one written in single precision raises
        ValueError there, as does a device torch cannot use. The rest of the decode stays on the CPU."""
        self._check_description_device(description, device)
        with self._on_device(device):
            return super().decode(description, domain)

    def decode_prefix(
        self, description: Description, domain: Domain, level: int, *, device: str = "cpu"
    ) -> np.ndarray:
        """The prefix decode of a progressive codec (``rfsq``, ``tessellation``); ``device`` as in :meth:`decode`."""
        self._check_description_device(description, device)
        with self._on_device(device):
            return self._decode_prefix(description, domain, level)

    def _decode_prefix(self, description: Description, domain: Domain, level: int) -> np.ndarray:
        return super().decode_prefix(description, domain, level)

    # training -----------------------------------------------------------------------------------------------------
    def fit(self, samples, domain: Domain, **kwargs):
        """Train on fields of ``domain`` (see :func:`teselado.learned.train.fit`); returns the training record."""
        from teselado.learned.train import fit

        return fit(self, samples, domain, **kwargs)

    def _caches(self) -> list[DomainCache]:
        """Every per-domain cache of the codec (reserved while a per-field fit runs)."""
        return [v for v in vars(self).values() if isinstance(v, DomainCache)]

    def _scale_range(self, fields: list[np.ndarray], domain: Domain, lo: float, hi: float) -> tuple[float, float]:
        """The (lo, hi) the model is trained with and stores, from the training fields, their domain (or one per field)
        and their value range. The default keeps the range; a codec that scales by another statistic returns it as
        a pair."""
        return lo, hi

    def _prepare(self, fields: list[np.ndarray], domain: Domain, lo: float, hi: float, val_domains=None) -> Any:
        """Per-training-run context for sampling and validation (for example the tessellation). ``domain`` is a list
        with one domain per field when ``multi_domain`` is True and the fields have distinct domains;
        ``val_domains`` (one Domain or a list) are the validation domains, for codecs that build structures per domain
        before the timed steps."""
        return None

    def _train_batch(self, ctx: Any, fields: list[np.ndarray], domain: Domain, rng, batch: int, lo: float, hi: float):
        raise NotImplementedError

    def _train_loss(self, module: torch.nn.Module, batch) -> torch.Tensor:
        raise NotImplementedError

    def _validate(self, module: torch.nn.Module, ctx: Any, fields, domain: Domain, lo: float, hi: float, device):
        """Metrics on whole validation fields; must include ``rel_l2`` (and ``rel_l2_mean``, the patch-mean reference,
        when the codec predicts patch means)."""
        raise NotImplementedError


def relative_l2(pred: np.ndarray, x: np.ndarray) -> float:
    """||pred - x|| over ||x - mean(x)|| in field units (1 in the denominator for a constant field)."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    den = float(np.linalg.norm(a - a.mean()))
    return float(np.linalg.norm(np.asarray(pred, dtype=np.float64).reshape(-1) - a)) / (den if den > 0 else 1.0)


def distinct_domains(*domains) -> list[Domain]:
    """The distinct Domains among Domains and lists of Domains (None skipped): by object identity first, then by
    ``sha256()``, in first-seen order."""
    seen_id: set[int] = set()
    by_hash: dict[str, Domain] = {}
    for item in domains:
        if item is None:
            continue
        for d in [item] if isinstance(item, Domain) else item:
            if id(d) in seen_id:
                continue
            seen_id.add(id(d))
            by_hash.setdefault(d.sha256(), d)
    return list(by_hash.values())
