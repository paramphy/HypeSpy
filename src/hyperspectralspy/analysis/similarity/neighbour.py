
"""Spatial-neighbour spectral similarity for hyperspectral cubes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .correlation import spectral_correlation
from .distance import euclidean_distance
from .spectral_angle import spectral_angle


@dataclass(frozen=True)
class NeighbourSimilarityResult:
    """Spatial maps of average neighbour-to-neighbour similarity."""

    correlation: np.ndarray
    spectral_angle: np.ndarray
    euclidean_distance: np.ndarray

    valid_neighbour_count: np.ndarray
    correlation_count: np.ndarray
    spectral_angle_count: np.ndarray
    euclidean_distance_count: np.ndarray

    connectivity: int


def _neighbour_offsets(connectivity):
    if connectivity == 4:
        return ((0, 1), (1, 0))

    if connectivity == 8:
        return ((0, 1), (1, -1), (1, 0), (1, 1))

    raise ValueError("connectivity must be either 4 or 8.")


def neighbour_spectral_similarity(
    data,
    *,
    mask=None,
    connectivity=8,
):
    """Compare every pixel spectrum with its spatial neighbours.

    Parameters
    ----------
    data : ndarray
        Hyperspectral data: (lines, samples, bands).

    mask : ndarray of bool, optional
        Valid spatial pixels: (lines, samples).

    connectivity : {4, 8}
        4: horizontal and vertical neighbours.
        8: horizontal, vertical and diagonal neighbours.

    Returns
    -------
    NeighbourSimilarityResult
        Mean metric maps and corresponding comparison-count maps.

    Notes
    -----
    No smoothing, normalization or interpolation is applied.

    Each pair is evaluated once and contributes to both pixels.
    """
    cube = np.asarray(data, dtype=np.float64)

    if cube.ndim != 3:
        raise ValueError(
            "data must have shape (lines, samples, bands)."
        )

    height, width, bands = cube.shape

    if bands < 2:
        raise ValueError("At least two spectral bands are required.")

    offsets = _neighbour_offsets(connectivity)

    if mask is None:
        valid_pixels = np.ones(
            (height, width),
            dtype=bool,
        )
    else:
        valid_pixels = np.asarray(mask, dtype=bool).copy()

        if valid_pixels.shape != (height, width):
            raise ValueError(
                "mask must have shape (lines, samples)."
            )

    valid_pixels &= np.all(np.isfinite(cube), axis=2)

    corr_sum = np.zeros((height, width), dtype=np.float64)
    angle_sum = np.zeros((height, width), dtype=np.float64)
    distance_sum = np.zeros((height, width), dtype=np.float64)

    count = np.zeros((height, width), dtype=np.uint16)
    corr_count = np.zeros_like(count)
    angle_count = np.zeros_like(count)
    distance_count = np.zeros_like(count)

    def accumulate(total, count_map, values, valid, slices):
        y0, y1, x0, x1, ny0, ny1, nx0, nx1 = slices

        source_total = total[y0:y1, x0:x1]
        target_total = total[ny0:ny1, nx0:nx1]

        source_count = count_map[y0:y1, x0:x1]
        target_count = count_map[ny0:ny1, nx0:nx1]

        source_total[valid] += values[valid]
        target_total[valid] += values[valid]

        source_count[valid] += 1
        target_count[valid] += 1

    for dy, dx in offsets:

        # Slice boundaries prevent wrapping at image edges.
        y0 = max(0, -dy)
        y1 = min(height, height - dy)

        x0 = max(0, -dx)
        x1 = min(width, width - dx)

        ny0, ny1 = y0 + dy, y1 + dy
        nx0, nx1 = x0 + dx, x1 + dx

        slices = (
            y0, y1, x0, x1,
            ny0, ny1, nx0, nx1,
        )

        source = cube[y0:y1, x0:x1, :]
        neighbour = cube[ny0:ny1, nx0:nx1, :]

        pair_valid = (
            valid_pixels[y0:y1, x0:x1]
            & valid_pixels[ny0:ny1, nx0:nx1]
        )

        if not np.any(pair_valid):
            continue

        corr = spectral_correlation(source, neighbour)
        angle = spectral_angle(source, neighbour)
        distance = euclidean_distance(source, neighbour)

        corr_valid = pair_valid & np.isfinite(corr)
        angle_valid = pair_valid & np.isfinite(angle)
        distance_valid = pair_valid & np.isfinite(distance)

        # Metric-specific counts preserve valid SAM and distance
        # comparisons even when Pearson correlation is undefined.
        accumulate(
            corr_sum, corr_count, corr, corr_valid, slices
        )
        accumulate(
            angle_sum, angle_count, angle, angle_valid, slices
        )
        accumulate(
            distance_sum, distance_count, distance,
            distance_valid, slices
        )

        source_count = count[y0:y1, x0:x1]
        target_count = count[ny0:ny1, nx0:nx1]

        source_count[pair_valid] += 1
        target_count[pair_valid] += 1

    def mean_map(total, count_map):
        return np.divide(
            total,
            count_map,
            out=np.full(
                (height, width),
                np.nan,
                dtype=np.float64,
            ),
            where=count_map > 0,
        )

    return NeighbourSimilarityResult(
        correlation=mean_map(corr_sum, corr_count),
        spectral_angle=mean_map(angle_sum, angle_count),
        euclidean_distance=mean_map(
            distance_sum, distance_count
        ),
        valid_neighbour_count=count,
        correlation_count=corr_count,
        spectral_angle_count=angle_count,
        euclidean_distance_count=distance_count,
        connectivity=connectivity,
    )
