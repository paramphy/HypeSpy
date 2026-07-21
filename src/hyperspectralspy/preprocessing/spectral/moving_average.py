"""
Moving average spectral smoothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from scipy.ndimage import uniform_filter1d

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def moving_average(
    cube: HyperspectralCube,
    size: int = 5,
    mode: str = "nearest",
) -> HyperspectralCube:
    """
    Apply moving average smoothing to every spectrum in a hyperspectral cube.

    The filter is applied independently to the spectrum of every pixel.
    Spatial information is preserved.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    size : int, default=5
        Length of the moving average window.
        Must be a positive odd integer.

    mode : str, default="nearest"
        Boundary handling mode passed to
        ``scipy.ndimage.uniform_filter1d``.

    Returns
    -------
    HyperspectralCube
        Smoothed hyperspectral cube.

    Raises
    ------
    ValueError
        If the supplied parameters are invalid.
    """

    # -----------------------------
    # Validate parameters
    # -----------------------------
    if size <= 0:
        raise ValueError("size must be positive.")

    if size % 2 == 0:
        raise ValueError("size must be an odd integer.")

    if size > cube.data.shape[2]:
        raise ValueError("size cannot exceed the number of spectral bands.")

    # -----------------------------
    # Smooth spectra
    # -----------------------------
    new_data = uniform_filter1d(
        cube.data,
        size=size,
        axis=2,
        mode=mode,
    )

    # -----------------------------
    # Return new cube
    # -----------------------------
    return cube._new_from_data(new_data)
