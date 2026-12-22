"""
Spectral resampling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import interp1d

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def resample(
    cube: HyperspectralCube,
    wavelengths,
    method: str = "linear",
) -> HyperspectralCube:
    """
    Resample spectra to a new wavelength grid.

    Each spectrum is independently interpolated onto the supplied
    wavelength axis while preserving the spatial dimensions.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    wavelengths : array-like
        Target wavelength grid.

    method : str, default="linear"
        Interpolation method.

        Supported methods are those accepted by
        scipy.interpolate.interp1d, including

        - "linear"
        - "nearest"
        - "zero"
        - "slinear"
        - "quadratic"
        - "cubic"

    Returns
    -------
    HyperspectralCube
        Resampled hyperspectral cube.

    Raises
    ------
    ValueError
        If the cube does not contain wavelength information.
    """

    if cube.wavelengths is None:
        raise ValueError("Cube does not contain wavelength information.")

    target = np.asarray(wavelengths, dtype=np.float64)

    if target.ndim != 1:
        raise ValueError("wavelengths must be a one-dimensional array.")

    data = cube.data.astype(np.float64)

    interpolator = interp1d(
        cube.wavelengths,
        data,
        axis=2,
        kind=method,
        bounds_error=False,
        fill_value="extrapolate",
    )

    new_data = interpolator(target)

    new_cube = cube._new_from_data(new_data)

    new_cube.wavelengths = target

    return new_cube
