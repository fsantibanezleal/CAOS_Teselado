"""Errors shared by the codecs."""
from __future__ import annotations


class NotApplicableError(ValueError):
    """A codec cannot run on this domain kind or shape; the message gives the reason.

    The product records the (codec, domain) cell as not applicable with that reason instead of a failure.
    """


__all__ = ["NotApplicableError"]
