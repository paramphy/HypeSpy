"""
Spectral band cropping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def crop_bands(
    cube: HyperspectralCube,
    start: float,
    stop: float,
) -> HyperspectralCube:
    """
    Crop a hyperspectral cube to a wavelength range.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    start : float
        Starting wavelength.

    stop : float
        Ending wavelength.

    Returns
    -------
    HyperspectralCube
        Cropped hyperspectral cube.

    Raises
    ------
    ValueError
        If wavelength information is unavailable or the range is invalid.
    """

    if cube.wavelengths is None:
        raise ValueError("Cube does not contain wavelength information.")

    if start >= stop:
        raise ValueError("start must be smaller than stop.")

    wavelengths = np.asarray(cube.wavelengths)

    mask = (wavelengths >= start) & (wavelengths <= stop)

    if not np.any(mask):
        raise ValueError("No spectral bands fall within the requested wavelength range.")

    new_data = cube.data[:, :, mask]
    new_wavelengths = wavelengths[mask]

    new_cube = cube._new_from_data(new_data)
    new_cube.wavelengths = new_wavelengths

    return new_cube
