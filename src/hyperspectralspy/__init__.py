"""
HyperspectralSpy
================

A Python library for hyperspectral image analysis.

The public API is intentionally small.

Examples
--------
>>> import hyperspectralspy as hs

>>> cube = hs.load("sample.bil")

>>> cube.band(20)

>>> cube.spectrum(100, 50)
"""

from .core import HyperspectralCube
from .loaders import load
from .version import __version__

__all__ = [
    "HyperspectralCube",
    "load",
    "__version__",
]
