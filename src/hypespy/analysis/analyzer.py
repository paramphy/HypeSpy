"""
Cube analysis interface.

This module defines the CubeAnalyzer class, which provides the primary
analysis interface for a HyperspectralCube.
"""

from __future__ import annotations

from .bandgap import bandgap_from_cube
from .clustering import agglomerative, dbscan, gaussian_mixture, kmeans, minibatch_kmeans, spectral
from .decomposition import ica, nmf, pca, truncated_svd
from .derivatives import spectral_derivative
from .similarity import neighbour_spectral_similarity
from .statistics import (
    cube_max,
    cube_mean,
    cube_median,
    cube_min,
    cube_percentile,
    cube_std,
)
from .thickness import estimate_thickness_map


class CubeAnalyzer:
    """
    Analysis interface for a HyperspectralCube.

    Users should normally access this class through:

        cube.analysis
    """

    def __init__(self, cube):
        self._cube = cube

    def bandgap(self, **kwargs):
        """Perform pixelwise Tauc-style bandgap analysis on this cube.

        See :func:`hyperspectralspy.analysis.bandgap_from_cube` for supported
        options, including fixed and automatically edge-centred fit windows.
        """
        return bandgap_from_cube(self._cube, **kwargs)

    def thickness_envelope(self, **kwargs):
        """Estimate pixelwise thin-film thickness from reflectance fringes.

        See :func:`hyperspectralspy.analysis.estimate_thickness_map` for
        wavelength-window, fringe-detection, refractive-index, and mask options.
        """
        return estimate_thickness_map(self._cube, **kwargs)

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

    def pca(self, *args, **kwargs):
        """
        Perform Principal Component Analysis (PCA).
        """
        return pca(self._cube, *args, **kwargs)

    def nmf(self, *args, **kwargs):
        """
        Perform Non-negative Matrix Factorization (NMF).
        """
        return nmf(self._cube, *args, **kwargs)

    def ica(self, *args, **kwargs):
        """
        Perform Independent Component Analysis (ICA).
        """
        return ica(self._cube, *args, **kwargs)

    def truncated_svd(self, *args, **kwargs):
        """
        Perform Truncated Singular Value Decomposition (SVD).
        """
        return truncated_svd(self._cube, *args, **kwargs)
    
    #---------------------------------------------------------
    # Clustering
    #---------------------------------------------------------

    def kmeans(
        self,
        *args,
        **kwargs,
    ):
        """
        Perform K-Means clustering.
        """
        return kmeans(
            self._cube,
            *args,
            **kwargs,
        )

    def minibatch_kmeans(self, *args, **kwargs):
        """Perform MiniBatch K-Means clustering."""
        return minibatch_kmeans(self._cube, *args, **kwargs)
    
    def dbscan(
        self,
        *args,
        **kwargs,
    ):
        """
        Perform DBSCAN clustering.
        """
        return dbscan(
            self._cube,
            *args,
            **kwargs,
        )
    
    def agglomerative(
        self,
        *args,
        **kwargs,
    ):
        """
        Perform Agglomerative Clustering.
        """
        return agglomerative(
            self._cube,
            *args,
            **kwargs,
        )
    
    def spectral(
        self,
        *args,
        **kwargs,
    ):
        """
        Perform Spectral Clustering.
        """
        return spectral(
            self._cube,
            *args,
            **kwargs,
        )
    
    def gaussian_mixture(
        self,
        *args,
        **kwargs,
    ):
        """
        Perform Gaussian Mixture clustering.
        """
        return gaussian_mixture(
            self._cube,
            *args,
            **kwargs,
        )

    # ---------------------------------------------------------
    # Spectral Derivative Analysis
    # ---------------------------------------------------------

    def derivative(self, order=1, method="gradient"):
        """
        Calculate spectral derivatives.

        Parameters
        ----------
        order : int
            1 for first derivative, 2 for second derivative.
        """
        return spectral_derivative(
            self._cube,
            order=order,
            method=method,
        )

    def first_derivative(self, method="gradient"):
        """Calculate the first spectral derivative."""
        return spectral_derivative(
            self._cube,
            order=1,
            method=method,
        )

    def second_derivative(self, method="gradient"):
        """Calculate the second spectral derivative."""
        return spectral_derivative(
            self._cube,
            order=2,
            method=method,
        )

        # ---------------------------------------------------------
    # Spectral similarity analysis
    # ---------------------------------------------------------

    def neighbour_similarity(self, *, mask=None, connectivity=8):
        """Compare every pixel spectrum with its spatial neighbours."""

        return neighbour_spectral_similarity(
            self._cube.data,
            mask=mask,
            connectivity=connectivity,
        )

    def neighbor_similarity(self, *, mask=None, connectivity=8):
        """US-English alias for neighbour_similarity()."""

        return self.neighbour_similarity(
            mask=mask,
            connectivity=connectivity,
        )
        
    # ---------------------------------------------------------
    # Representation
    # ---------------------------------------------------------

    def __repr__(self):

        return f"{self.__class__.__name__}" f"(cube='{self._cube.name}')"
