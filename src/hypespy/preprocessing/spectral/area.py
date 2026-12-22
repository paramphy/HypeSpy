"""
Area (L1) spectral normalization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def area(cube: HyperspectralCube) -> HyperspectralCube:
    """
    Apply area (L1) normalization independently to every spectrum.

    Each spectrum is divided by the sum of its intensities, resulting in
    spectra whose total area equals one.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    Returns
    -------
    HyperspectralCube
        Area-normalized hyperspectral cube.
    """

    data = cube.data.astype(np.float64)

    area = np.sum(
        data,
        axis=2,
        keepdims=True,
    )

    # Avoid division by zero
    area[area == 0] = 1.0

    normalized = data / area

    return cube._new_from_data(normalized)
