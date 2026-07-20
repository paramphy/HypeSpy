"""
Cube analysis interface.

This module defines the CubeAnalyzer class, which provides the primary
analysis interface for a HyperspectralCube.
"""

from __future__ import annotations

from .statistics import (
    cube_mean,
    cube_std,
    cube_min,
    cube_max,
    cube_median,
    cube_percentile,
)


class CubeAnalyzer:
    """
    Analysis interface for a HyperspectralCube.

    Users should normally access this class through:

        cube.analysis
    """

    def __init__(self, cube):
        self._cube = cube

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    def mean(self):
        """Return the mean intensity."""
        return cube_mean(self._cube)

    def std(self):
        """Return the standard deviation."""
        return cube_std(self._cube)

    def min(self):
        """Return the minimum intensity."""
        return cube_min(self._cube)

    def max(self):
        """Return the maximum intensity."""
        return cube_max(self._cube)

    def median(self):
        """Return the median intensity."""
        return cube_median(self._cube)

    def percentile(self, q):
        """
        Return the q-th percentile.

        Parameters
        ----------
        q : float
            Percentile between 0 and 100.
        """
        return cube_percentile(self._cube, q)

    # ---------------------------------------------------------
    # Representation
    # ---------------------------------------------------------

    def __repr__(self):

        return (
            f"{self.__class__.__name__}"
            f"(cube='{self._cube.name}')"
        )