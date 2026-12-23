"""
Spectral derivative dispatcher.
"""

from __future__ import annotations

from .savitzky_golay_derivative import savitzky_golay_derivative

_METHODS = {
    "savitzky_golay": savitzky_golay_derivative,
}


def derivative(cube, method: str = "savitzky_golay", **kwargs):
    """
    Compute spectral derivatives of a hyperspectral cube.

    The derivative is computed independently for each pixel spectrum while
    preserving the spatial dimensions of the cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    method : str, default="savitzky_golay"
        Derivative algorithm to use.

    **kwargs
        Additional keyword arguments passed to the selected derivative
        implementation.

    Returns
    -------
    HyperspectralCube
        Cube containing the derivative spectra.

    Raises
    ------
    ValueError
        If an unsupported derivative method is specified.
    """

    method = method.lower()

    if method not in _METHODS:
        supported = ", ".join(_METHODS.keys())
        raise ValueError(
            f"Unknown derivative method '{method}'. " f"Supported methods are: {supported}."
        )

    return _METHODS[method](cube, **kwargs)
