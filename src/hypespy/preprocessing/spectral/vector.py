"""
Vector (L2) spectral normalization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def vector(cube: HyperspectralCube) -> HyperspectralCube:
    """
    Apply vector (L2) normalization independently to every spectrum.

    Each spectrum is divided by its Euclidean norm, resulting in spectra
    with unit length while preserving their relative shape.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    Returns
    -------
    HyperspectralCube
        Vector-normalized hyperspectral cube.
    """

    data = cube.data.astype(np.float64)

    norm = np.linalg.norm(
        data,
        axis=2,
        keepdims=True,
    )

    # Avoid division by zero
    norm[norm == 0] = 1.0

    normalized = data / norm

    return cube._new_from_data(normalized)
