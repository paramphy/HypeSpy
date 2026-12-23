"""
Spectral preprocessing algorithms.

This subpackage contains preprocessing methods that operate
along the spectral (wavelength) dimension of a hyperspectral
cube.

Examples
--------
>>> cube2 = cube.preprocess.smooth(
...     method="savitzky_golay",
...     window_length=11,
...     polyorder=2,
... )
"""

from .smooth import smooth

__all__ = [
    "smooth",
]
