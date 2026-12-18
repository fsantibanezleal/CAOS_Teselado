"""Codecs: the protocol, the registry and the built-in codecs."""
from teselado import certify as _certify  # noqa: E402,F401  (registers certified, lsq-projection and tightened-bound)
from teselado.codecs import external as _external  # noqa: F401  (registers zstd, sz3, zfp and sperr)
from teselado.codecs import legendre as _legendre  # noqa: F401  (registers legendre)
from teselado.codecs import lorenzo as _lorenzo  # noqa: F401  (registers the Lorenzo codec)
from teselado.codecs import pod as _pod  # noqa: F401  (registers patch-pca)
from teselado.codecs import shapegain as _shapegain  # noqa: F401  (registers shape-gain-vq)
from teselado.codecs.base import Codec, EscapeCoder, available, check_input, get, register
from teselado.codecs.errors import NotApplicableError

__all__ = ["Codec", "EscapeCoder", "NotApplicableError", "available", "check_input", "get", "register"]
