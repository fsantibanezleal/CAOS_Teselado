import subprocess
import sys
import textwrap

import pytest

LIBS = ["pysz", "zfpy", "hdf5plugin", "h5py", "zstandard"]


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)


def test_import_teselado_works_without_the_optional_libraries():
    code = f"""
        import sys
        for m in {LIBS!r}:
            sys.modules[m] = None
        import teselado, teselado.codecs
        from teselado.codecs import available, get
        assert {{"zstd", "sz3", "zfp", "sperr", "patch-pca", "shape-gain-vq", "legendre"}} <= set(available())
        get("patch-pca"); get("legendre")
        for cid in ("zstd", "sz3", "zfp", "sperr"):
            try:
                get(cid)
            except ImportError as exc:
                assert "teselado[codecs]" in str(exc), str(exc)
            else:
                raise SystemExit("no ImportError for " + cid)
        print("ok")
    """
    r = _run(code)
    assert r.returncode == 0 and r.stdout.strip() == "ok", (r.stdout, r.stderr)


@pytest.mark.parametrize("lib,cid", [("pysz", "sz3"), ("zfpy", "zfp"), ("zstandard", "zstd"), ("hdf5plugin", "sperr")])
def test_a_missing_library_raises_import_error_naming_the_extra(monkeypatch, lib, cid):
    from teselado.codecs import get

    monkeypatch.setitem(sys.modules, lib, None)
    with pytest.raises(ImportError, match=r"pip install teselado\[codecs\]"):
        get(cid)
