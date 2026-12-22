"""
Min-Max spectral normalization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def minmax(cube: HyperspectralCube) -> HyperspectralCube:
    """
    Apply Min-Max normalization independently to every spectrum.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    Returns
    -------
    HyperspectralCube
        Normalized cube.
    """

    data = cube.data.astype(np.float64)

    minimum = np.min(data, axis=2, keepdims=True)
    maximum = np.max(data, axis=2, keepdims=True)

    denominator = maximum - minimum

    # Avoid division by zero for constant spectra
    denominator[denominator == 0] = 1.0

    normalized = (data - minimum) / denominator

    return cube._new_from_data(normalized)
