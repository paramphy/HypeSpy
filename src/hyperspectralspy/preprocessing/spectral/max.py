"""
Maximum spectral normalization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def max_normalize(cube: HyperspectralCube) -> HyperspectralCube:
    """
    Normalize each spectrum by its maximum intensity.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    Returns
    -------
    HyperspectralCube
        Maximum-normalized hyperspectral cube.
    """

    data = cube.data.astype(np.float64)

    maximum = np.max(data, axis=2, keepdims=True)

    # Avoid division by zero
    maximum[maximum == 0] = 1.0

    normalized = data / maximum

    return cube._new_from_data(normalized)
