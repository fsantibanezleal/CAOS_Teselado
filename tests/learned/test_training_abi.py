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
PINNED = {
    "aepredictor.py": "f720ee98aa9279fd529943721ff1a50f343e18241d70357281a5fa06b4563b83",
    "base.py": "4d0b1c503a1e94263a8eee141277bce9dce16b55c681e077234f038e19a8cb85",
    "checkpoint.py": "e3da39ee6ec88f51a95f78f8170f545004be0657f153b9450d9901664679f5f1",
    "nets.py": "f1839dfb895a127f1a7e193b66d4139fe8e7cd8bd98848e191ebf6a63a82effd",
    "project.py": "bc3947d901495138b0b939846afceff0cc4e654293a051d83380e6a4f50d6e39",
    "setfield.py": "aa6a1c9b503a53525ebe81275a63ed96c18af8ee1bb02eee3cef441ef5b8478d",
    "tessellation.py": "638396c933205f1b31435f052fdcee5b34891e05735d8f3ae41d58ade74798e1",
    "tokenizer.py": "aea93b4a51d1f03754f376689a8e176665265de150631da06be424ec48734dbe",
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
