"""
Core data structures for HyperspectralSpy.

The core package contains the fundamental objects used throughout
the library. These objects represent hyperspectral data and are
shared by the IO, preprocessing, analysis, visualization, and
machine learning modules.
"""

from .cube import HyperspectralCube

__all__ = [
    "HyperspectralCube",
]
