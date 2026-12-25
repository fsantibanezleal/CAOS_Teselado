"""The training fingerprint: what `fit` trains and how a checkpoint loads, identified apart from the release number."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import textwrap
from pathlib import Path

LEARNED = Path(__file__).resolve().parents[2] / "teselado" / "learned"

# sha256 of every module under teselado/learned/ (except __init__.py), source normalized to LF with the trailing
# whitespace of every line stripped. Pinned on the code of v0.01.001 (the release that set TRAINING_ABI = 1).
# tessellation.py: re-pinned for the tree guard (encode-only; fit and the checkpoint loader do not call it).
# base.py, train.py, setfield.py: re-pinned for the scaling hook and set-field's deviation scale; only set-field's
# training changed, so training_abi gives it its own entry and TRAINING_ABI stays 1.
# setfield.py, tessellation.py, tokenizer.py: re-pinned for the residual grid. Each gained `residual_grid = True` and a
# `_prediction` method cut out of `_decode`, which is now that prediction plus the residual. `fit`, the losses, the
# networks and the checkpoint loader call neither, so what is trained and how it loads are unchanged.
# base.py, setfield.py, tessellation.py, tokenizer.py: re-pinned for `residual_coding`, an encode-time choice of how the
# residual's integers are coded. It stays out of `arch_params()` and of the state, and `fit`, the losses, the networks
# and the checkpoint loader do not use it.
# tessellation.py: re-pinned for the record of a kept fixed tree, moved to certify.recording_base (encode-only).
# tessellation.py, tokenizer.py: re-pinned for the sealed header (checked before a decode, rebuilt after an
# encode); fit and the loader use neither.
# nets.py: re-pinned for the dead-code keyword the library supports: the same reset rule, so nothing trained changes.
# aepredictor.py, base.py, nets.py, setfield.py, tessellation.py, tokenizer.py: re-pinned for `decoder_precision`, the
# precision of the passes from the symbols to the prediction. It stays out of `arch_params()` and of the state, and
# `fit`, the losses, the networks and the checkpoint loader do not use it.
PINNED = {
    "aepredictor.py": "0e36c03d30f630b9c6a2ced285d703b9b240ca60c8b51f9c1ea364d3304344fe",
    "base.py": "486e91737301b282a67ba05ea735ae4ed5b3f07b812c12973d87663b97946bca",
    "checkpoint.py": "e3da39ee6ec88f51a95f78f8170f545004be0657f153b9450d9901664679f5f1",
    "nets.py": "3f6f3742b642ffab890c9c4f62ed45365e6001e8c06873186f908477e88d8533",
    "project.py": "bc3947d901495138b0b939846afceff0cc4e654293a051d83380e6a4f50d6e39",
    "setfield.py": "efc302d1afa39380300eb07d9afe32da85290972b86fc1bc30c04412f0f1ab40",
    "tessellation.py": "6851bc38b76758efee20a1255f019cafe8cd604a3ade1c4b5c032f849f239b6e",
    "tokenizer.py": "9eda0265df84170762933f3d77adfcdc28ccb399e188c7e39e34948c6073c5c9",
    "train.py": "8b868a4ac795b66c41e7df0e555705d60265fdef275c8f69f93067d3e2b27f14",
}


def _normalized(path: Path) -> str:
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n"))


def _digests() -> dict[str, str]:
    return {
        p.name: hashlib.sha256(_normalized(p).encode("utf-8")).hexdigest()
        for p in sorted(LEARNED.glob("*.py"))
        if p.name != "__init__.py"
    }


def test_training_abi_imports_without_torch():
    code = textwrap.dedent(
        """
        import sys
        import teselado.training_abi as t
        assert "torch" not in sys.modules, "torch was imported"
        assert isinstance(t.TRAINING_ABI, int) and not isinstance(t.TRAINING_ABI, bool)
        print("ok")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.stdout, r.stderr)


def test_training_abi_values():
    import teselado.training_abi as t

    assert isinstance(t.TRAINING_ABI, int) and not isinstance(t.TRAINING_ABI, bool) and t.TRAINING_ABI >= 1
    assert isinstance(t.TRAINING_ABI_SINCE, str) and re.fullmatch(r"\d+\.\d+\.\d+", t.TRAINING_ABI_SINCE)
    assert t.__doc__ and "checkpoint" in t.__doc__


def test_training_abi_is_not_exported_by_the_package():
    import teselado

    assert not hasattr(teselado, "TRAINING_ABI")


def test_learned_code_matches_the_pin():
    """The learned modules are the code that `fit` trains with and a checkpoint loads into."""
    now = _digests()
    assert now == PINNED, (
        "The code under teselado/learned/ changed. If what `fit` trains or how a checkpoint loads changed for one "
        "codec, add or bump that codec's entry in the per-codec table of teselado/training_abi.py (read by of()); if "
        "for every learned codec, bump TRAINING_ABI and set TRAINING_ABI_SINCE to the next release; otherwise only "
        f"update the pin in this test. Current digests: {now}"
    )
