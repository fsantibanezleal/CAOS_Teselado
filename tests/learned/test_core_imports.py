import subprocess
import sys
import textwrap


def test_core_imports_without_torch():
    """The core and the codecs package import with torch unimportable and never load it; the learned codecs are
    registered only by importing teselado.learned, which names the extra when torch is missing."""
    code = textwrap.dedent(
        """
        import sys
        sys.modules["torch"] = None
        import teselado, teselado.codecs
        from teselado.codecs import available
        assert "torch" not in {m.split(".")[0] for m in sys.modules if sys.modules[m] is not None}, "torch was imported"
        assert not {"vqvae", "fsq", "rfsq", "ae-predictor", "set-field"} & set(available()), available()
        try:
            import teselado.learned
        except ImportError as exc:
            assert 'pip install "teselado[learned]"' in str(exc), str(exc)
        else:
            raise SystemExit("teselado.learned imported without torch")
        print("ok")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.stdout, r.stderr)
