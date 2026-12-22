"""Learned tokenizers: ``vqvae``, ``fsq``, ``rfsq``, ``ae-predictor`` and ``set-field``, each an error-bounded codec,
and the bound-targeted ``tessellation`` with the full ``tesela`` codec.

Importing this module registers them in :mod:`teselado.codecs` (the core never imports it, so the core needs no torch).
Install the extra with ``pip install "teselado[learned]"``.
"""
from __future__ import annotations

try:
    import einops  # noqa: F401
    import torch  # noqa: F401
    import vector_quantize_pytorch  # noqa: F401
except ImportError as exc:
    raise ImportError(
        'teselado.learned needs torch, vector-quantize-pytorch and einops: pip install "teselado[learned]"'
    ) from exc

from teselado.learned import aepredictor as _ae  # noqa: E402,F401  (registers ae-predictor)
from teselado.learned import setfield as _setfield  # noqa: E402,F401  (registers set-field)
from teselado.learned import tessellation as _tessellation  # noqa: E402,F401  (registers tessellation and tesela)
from teselado.learned import tokenizer as _tokenizer  # noqa: E402,F401  (registers vqvae, fsq and rfsq)
from teselado.learned.aepredictor import AePredictorCodec  # noqa: E402
from teselado.learned.checkpoint import Checkpoint, load_checkpoint, save_checkpoint  # noqa: E402
from teselado.learned.setfield import SetFieldCodec  # noqa: E402
from teselado.learned.tessellation import TeselaCodec, TessellationCodec  # noqa: E402
from teselado.learned.tokenizer import FsqCodec, ResidualFsqCodec, VqVaeCodec  # noqa: E402
from teselado.learned.train import fit  # noqa: E402

__all__ = [
    "AePredictorCodec", "Checkpoint", "FsqCodec", "ResidualFsqCodec", "SetFieldCodec", "TeselaCodec",
    "TessellationCodec", "VqVaeCodec", "fit", "load_checkpoint", "save_checkpoint",
]
