"""Codecs: the protocol, the registry and the built-in codecs."""
from teselado import certify as _certify  # noqa: E402,F401  (registers certified, lsq-projection and tightened-bound)
from teselado.codecs import lorenzo as _lorenzo  # noqa: F401  (registers the Lorenzo codec)
from teselado.codecs.base import Codec, EscapeCoder, available, check_input, get, register

__all__ = ["Codec", "EscapeCoder", "available", "check_input", "get", "register"]
