"""Backward-compatible import alias for the former package name."""

import hypespy as _hypespy
from hypespy import *  # noqa: F401,F403
from hypespy import __version__ as __version__

__path__ = _hypespy.__path__
__all__ = getattr(_hypespy, "__all__", [])
