"""
Preprocessing module for HyperspectralSpy.

This module provides preprocessing routines for hyperspectral data,
including:

- Normalization
- Cropping
- Clipping
- Smoothing
- Background removal (future)
- Dead pixel correction (future)
- Spectral preprocessing (future)

The primary interface is the CubeProcessor class, which is accessed
through:

>>> cube.preprocess.normalize()
>>> cube.preprocess.crop()
>>> cube.preprocess.clip()
>>> cube.preprocess.smooth()
"""

from .processor import CubeProcessor

__all__ = [
    "CubeProcessor",
]
