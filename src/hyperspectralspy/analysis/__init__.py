"""
Analysis module for HyperspectralSpy.

This module provides analysis routines for hyperspectral data,
including:

- Statistical analysis
- Spectral analysis
- Spatial analysis
- Future machine learning utilities

The primary interface is the CubeAnalyzer class, which is accessed
through:

>>> cube.analysis.mean()
>>> cube.analysis.std()
>>> cube.analysis.histogram()
"""

from .analyzer import CubeAnalyzer

from .derivatives import (
    spectral_derivative,
    first_derivative,
    second_derivative,
)

from .similarity import (
    NeighbourSimilarityResult,
    euclidean_distance,
    neighbour_spectral_similarity,
    spectral_angle,
    spectral_correlation,
)

from .clustering import (
    kmeans,
    dbscan,
    agglomerative,
    spectral,
    gaussian_mixture,
)


__all__ = [
    "CubeAnalyzer",
    "spectral_derivative",
    "first_derivative",
    "second_derivative",
    "NeighbourSimilarityResult",
    "euclidean_distance",
    "neighbour_spectral_similarity",
    "spectral_angle",
    "spectral_correlation",
    "kmeans",
    "dbscan",
    "agglomerative",
    "spectral",
    "gaussian_mixture"
]
