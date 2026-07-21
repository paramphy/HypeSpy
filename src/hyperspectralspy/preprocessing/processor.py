"""
Cube preprocessing interface.

This module defines the CubeProcessor class, which provides the primary
preprocessing interface for a HyperspectralCube.
"""

from __future__ import annotations

from .geometric import clip, crop, flip, resize, rotate
from .normalize import normalize
from .spectral import gaussian, median, moving_average, savitzky_golay, smooth

# from .smooth import smooth


class CubeProcessor:
    """
    Preprocessing interface for a HyperspectralCube.

    Users should normally access this class through

    >>> cube.preprocess
    """

    def __init__(self, cube):
        self._cube = cube

    # ------------------------------------------------------------------
    # Intensity operations
    # ------------------------------------------------------------------

    def normalize(self, *args, **kwargs):
        """
        Normalize the hyperspectral cube.

        Returns
        -------
        HyperspectralCube
            Normalized copy of the cube.
        """
        return normalize(self._cube, *args, **kwargs)

    def clip(self, *args, **kwargs):
        """
        Clip intensity values.
            Returns
        -------
        HyperspectralCube
            Clipped copy of the cube.
        """
        return clip(self._cube, *args, **kwargs)

    # ------------------------------------------------------------------
    # Spatial operations
    # ------------------------------------------------------------------

    def crop(self, *args, **kwargs):
        """
        Crop the hyperspectral cube.

        Returns
        -------
        HyperspectralCube
            Cropped copy of the cube.
        """
        return crop(self._cube, *args, **kwargs)

    def flip(self, *args, **kwargs):
        """
        Flip the hyperspectral cube.
        """
        return flip(self._cube, *args, **kwargs)

    def rotate(self, *args, **kwargs):
        """
        Rotate the hyperspectral cube.
        """
        return rotate(self._cube, *args, **kwargs)

    def resize(self, *args, **kwargs):
        """
        Resize the hyperspectral cube.
        """
        return resize(self._cube, *args, **kwargs)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    # def smooth(self, *args, **kwargs):
    #    """
    #    Smooth the hyperspectral cube.
    #
    #    Returns
    #    -------
    #    HyperspectralCube
    #        Smoothed copy of the cube.
    #    """
    #    return smooth(self._cube, *args, **kwargs)
    #
    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    # --------------------------------------------------
    # Spectral operations
    # --------------------------------------------------

    def smooth(self, *args, **kwargs):
        """
        Smooth spectra of the hyperspectral cube.
        """
        return smooth(self._cube, *args, **kwargs)

    def gaussian(self, *args, **kwargs):
        """
        Apply Gaussian smoothing to the hyperspectral cube.
        """
        return gaussian(self._cube, *args, **kwargs)

    def median(self, *args, **kwargs):
        """
        Apply median smoothing to the hyperspectral cube.
        """
        return median(self._cube, *args, **kwargs)

    def moving_average(self, *args, **kwargs):
        """
        Apply moving average smoothing to the hyperspectral cube.
        """
        return moving_average(self._cube, *args, **kwargs)

    def savitzky_golay(self, *args, **kwargs):
        """
        Apply Savitzky-Golay smoothing to the hyperspectral cube.
        """
        return savitzky_golay(self._cube, *args, **kwargs)

    def __repr__(self):

        return f"{self.__class__.__name__}" f"(cube='{self._cube.name}')"
