"""HypeSpy: Python tools for hyperspectral image analysis.

Examples
--------
>>> import hypespy as hs
>>> cube = hs.load("sample.hdr")
"""

from .core import HyperspectralCube
from .loaders import load
from .version import __version__

__all__ = ["HyperspectralCube", "load", "__version__"]
