"""
Savitzky-Golay spectral smoothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from scipy.signal import savgol_filter

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def savitzky_golay(
    cube: HyperspectralCube,
    window_length: int = 5,
    polyorder: int = 2,
    mode: str = "interp",
) -> HyperspectralCube:
    """
    Apply Savitzky-Golay smoothing to every spectrum in a hyperspectral cube.

    The filter is applied independently to the spectrum of every pixel.
    Spatial information is preserved.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    window_length : int, default=11
        Length of the filter window. Must be a positive odd integer.

    polyorder : int, default=2
        Polynomial order used to fit the samples.
        Must be smaller than ``window_length``.

    mode : str, default="interp"
        Padding mode passed to ``scipy.signal.savgol_filter``.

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
    if window_length <= 0:
        raise ValueError("window_length must be positive.")

    if window_length % 2 == 0:
        raise ValueError("window_length must be an odd integer.")

    if polyorder < 0:
        raise ValueError("polyorder must be non-negative.")

    if polyorder >= window_length:
        raise ValueError("polyorder must be smaller than window_length.")

    if window_length > cube.data.shape[2]:
        raise ValueError("window_length cannot exceed the number of spectral bands.")

    # -----------------------------
    # Smooth spectra
    # -----------------------------
    new_data = savgol_filter(
        cube.data,
        window_length=window_length,
        polyorder=polyorder,
        axis=2,
        mode=mode,
    )

    # -----------------------------
    # Return new cube
    # -----------------------------
    return cube._new_from_data(new_data)
