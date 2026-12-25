"""teselado: error-bounded discrete descriptions of physical fields."""
from __future__ import annotations

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _version

    try:
        __version__ = _version("teselado")
    except PackageNotFoundError:  # running from a source tree that is not installed
        __version__ = "0.1.6"
except ImportError:  # pragma: no cover
    __version__ = "0.1.6"

__all__ = ["__version__"]
