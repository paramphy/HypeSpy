"""
Cube plotting interface.

This module defines the CubePlotter class, which provides the primary
visualization interface for a HyperspectralCube.

Examples
--------
>>> cube.plot.band(50)
>>> cube.plot.rgb()
>>> cube.plot.spectrum(100, 200)
"""

from __future__ import annotations

from .band import plot_band
from .rgb import plot_rgb
from .spectrum import plot_spectrum


class CubePlotter:
    """
    Visualization interface for a HyperspectralCube.

    Users should normally access this class through:

        cube.plot
    """

    def __init__(self, cube):
        self._cube = cube

    # ------------------------------------------------------------------
    # Band visualization
    # ------------------------------------------------------------------

    def band(self, band: int, **kwargs):
        """
        Display a single spectral band.

        Parameters
        ----------
        band : int
            Band index.
        """
        return plot_band(self._cube, band, **kwargs)

    # ------------------------------------------------------------------
    # RGB visualization
    # ------------------------------------------------------------------

    def rgb(self, **kwargs):
        """
        Display an RGB composite.
        """
        return plot_rgb(self._cube, **kwargs)

    # ------------------------------------------------------------------
    # Spectrum visualization
    # ------------------------------------------------------------------

    def spectrum(self, line: int, sample: int, **kwargs):
        """
        Plot the spectrum of a single pixel.
        """
        return plot_spectrum(
            self._cube,
            line,
            sample,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self):

        return (
            f"{self.__class__.__name__}"
            f"(cube='{self._cube.name}')"
        )