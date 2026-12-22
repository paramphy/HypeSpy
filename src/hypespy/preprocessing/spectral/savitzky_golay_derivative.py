"""
Savitzky-Golay spectral derivatives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from scipy.signal import savgol_filter

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def savitzky_golay_derivative(
    cube: HyperspectralCube,
    order: int = 1,
    window_length: int = 11,
    polyorder: int = 2,
    delta: float = 1.0,
    mode: str = "interp",
) -> HyperspectralCube:
    """
    Compute Savitzky-Golay derivatives for every spectrum in a
    hyperspectral cube.

    The derivative is computed independently for every pixel spectrum.
    Spatial information is preserved.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    order : int, default=1
        Derivative order.
        Supported values are 1 and 2.

    window_length : int, default=11
        Length of the filter window.
        Must be a positive odd integer.

    polyorder : int, default=2
        Polynomial order.
        Must be smaller than window_length.

    delta : float, default=1.0
        Sample spacing between spectral bands.

    mode : str, default="interp"
        Padding mode passed to scipy.signal.savgol_filter.

    Returns
    -------
    HyperspectralCube
        Cube containing derivative spectra.
    """

    # -----------------------------
    # Validate parameters
    # -----------------------------
    if order not in (1, 2):
        raise ValueError("Only first and second derivatives are currently supported.")

    if window_length <= 0:
        raise ValueError("window_length must be positive.")

    if window_length % 2 == 0:
        raise ValueError("window_length must be odd.")

    if polyorder >= window_length:
        raise ValueError("polyorder must be smaller than window_length.")

    if window_length > cube.data.shape[2]:
        raise ValueError("window_length cannot exceed the number of spectral bands.")

    if delta <= 0:
        raise ValueError("delta must be greater than zero.")

    # -----------------------------
    # Compute derivative
    # -----------------------------
    new_data = savgol_filter(
        cube.data,
        window_length=window_length,
        polyorder=polyorder,
        deriv=order,
        delta=delta,
        axis=2,
        mode=mode,
    )

    # -----------------------------
    # Return new cube
    # -----------------------------
    return cube._new_from_data(new_data)
