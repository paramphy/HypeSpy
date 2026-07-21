"""
Gaussian spectral smoothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from scipy.ndimage import gaussian_filter1d

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def gaussian(
    cube: HyperspectralCube,
    sigma: float = 1.0,
    mode: str = "nearest",
) -> HyperspectralCube:
    """
    Apply Gaussian smoothing to every spectrum in a hyperspectral cube.

    The filter is applied independently to the spectrum of every pixel.
    Spatial information is preserved.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    sigma : float, default=1.0
        Standard deviation of the Gaussian kernel.
        Must be greater than zero.

    mode : str, default="nearest"
        Boundary handling mode passed to
        ``scipy.ndimage.gaussian_filter1d``.

    Returns
    -------
    HyperspectralCube
        Smoothed hyperspectral cube.

    Raises
    ------
    ValueError
        If sigma is not positive.
    """

    # -----------------------------
    # Validate parameters
    # -----------------------------
    if sigma <= 0:
        raise ValueError("sigma must be greater than zero.")

    # -----------------------------
    # Smooth spectra
    # -----------------------------
    new_data = gaussian_filter1d(
        cube.data,
        sigma=sigma,
        axis=2,
        mode=mode,
    )

    # -----------------------------
    # Return new cube
    # -----------------------------
    return cube._new_from_data(new_data)
