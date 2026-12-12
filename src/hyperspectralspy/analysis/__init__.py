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
    minibatch_kmeans,
    dbscan,
    agglomerative,
    spectral,
    gaussian_mixture,
)

from .bandgap import (BandgapResult, bandgap_from_cube, optimize_tauc_map,
                      detect_tauc_edge, edge_centered_fit_range,
                      optimize_tauc_spectrum, tauc_transform)
from .optical import reflectance_to_pseudo_absorbance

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
    "minibatch_kmeans",
    "dbscan",
    "agglomerative",
    "spectral",
    "gaussian_mixture",
    "BandgapResult",
    "bandgap_from_cube",
    "optimize_tauc_map",
    "detect_tauc_edge",
    "edge_centered_fit_range",
    "optimize_tauc_spectrum",
    "tauc_transform",
    "reflectance_to_pseudo_absorbance",
]
