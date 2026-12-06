"""Spectral similarity analysis utilities."""

from .correlation import spectral_correlation
from .distance import euclidean_distance
from .neighbour import (
    NeighbourSimilarityResult,
    neighbour_spectral_similarity,
)
from .spectral_angle import spectral_angle

__all__ = [
    "spectral_correlation",
    "spectral_angle",
    "euclidean_distance",
    "NeighbourSimilarityResult",
    "neighbour_spectral_similarity",
]