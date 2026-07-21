"""
Cube preprocessing interface.

This module defines the CubeProcessor class, which provides the primary
preprocessing interface for a HyperspectralCube.
"""

from __future__ import annotations

from .crop import crop
from .normalize import normalize

# from .clip import clip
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

    # def clip(self, *args, **kwargs):
    #    """
    #    Clip intensity values.
    #
    #    Returns
    #    -------
    #    HyperspectralCube
    #        Clipped copy of the cube.
    #    """
    #    return clip(self._cube, *args, **kwargs)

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

    def __repr__(self):

        return f"{self.__class__.__name__}" f"(cube='{self._cube.name}')"
