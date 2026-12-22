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
from .distribution import plot_distribution
from .fringes import plot_fringe_detection
from .map import plot_map
from .multi_spectrum import plot_spectra
from .rgb import plot_rgb
from .roi_overlay import plot_roi_overlay
from .spectrum import plot_spectrum
from .tauc import plot_tauc_fit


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

    def roi_overlay(self, circle_result, rois, **kwargs):
        """Plot a detected film circle, its mask, and configured ROIs."""
        return plot_roi_overlay(self._cube, circle_result, rois, **kwargs)

    def map(self, image, **kwargs):
        """Plot a two-dimensional analysis result as a spatial map."""
        return plot_map(image, **kwargs)

    def spectra(self, wavelengths, spectra, labels, **kwargs):
        """Plot multiple spectra on a shared wavelength axis."""
        return plot_spectra(wavelengths, spectra, labels, **kwargs)

    def tauc_fit(self, energy_eV, quantity, transition, fit_result, **kwargs):
        """Plot a Tauc spectrum with initial and refined ROI fits."""
        return plot_tauc_fit(energy_eV, quantity, transition, fit_result, **kwargs)

    def distribution(self, values, **kwargs):
        """Plot a probability-density curve for finite analysis results."""
        return plot_distribution(values, **kwargs)

    def fringe_detection(self, result, **kwargs):
        """Plot detected reflectance extrema and their diagnostic envelopes."""
        return plot_fringe_detection(result, **kwargs)

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self):

        return f"{self.__class__.__name__}" f"(cube='{self._cube.name}')"
