"""
Standard Normal Variate (SNV) spectral preprocessing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def snv(cube: HyperspectralCube) -> HyperspectralCube:
    """
    Apply Standard Normal Variate (SNV) transformation independently to
    every spectrum in a hyperspectral cube.

    SNV centers each spectrum by subtracting its mean and then scales it
    by its standard deviation. The resulting spectra have zero mean and
    unit variance.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    Returns
    -------
    HyperspectralCube
        SNV-transformed hyperspectral cube.
    """

    # Convert to floating point for numerical stability
    data = cube.data.astype(np.float64)

    # Mean of each spectrum
    mean = np.mean(
        data,
        axis=2,
        keepdims=True,
    )

    # Standard deviation of each spectrum
    std = np.std(
        data,
        axis=2,
        keepdims=True,
    )

    # Prevent division by zero for constant spectra
    std[std == 0] = 1.0

    # Apply SNV
    transformed = (data - mean) / std

    return cube._new_from_data(transformed)
