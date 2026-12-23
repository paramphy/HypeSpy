"""
Spectral smoothing dispatcher.
"""

from __future__ import annotations

from .gaussian import gaussian
from .median import median
from .moving_average import moving_average
from .savitzky_golay import savitzky_golay

_METHODS = {
    "savitzky_golay": savitzky_golay,
    "gaussian": gaussian,
    "median": median,
    "moving_average": moving_average,
}


def smooth(
    cube,
    method: str = "savitzky_golay",
    **kwargs,
):
    """
    Smooth spectra in a hyperspectral cube.

    This function applies spectral smoothing independently to the
    spectrum of every pixel in the hyperspectral cube. The spatial
    dimensions are not modified.

    Parameters
    ----------
    cube
        Input hyperspectral cube.

    method
        Spectral smoothing algorithm.

        Supported methods are

        - ``"savitzky_golay"``
        - ``"gaussian"``
        - ``"median"``
        - ``"moving_average"``

    **kwargs
        Additional keyword arguments passed to the selected
        smoothing algorithm.

    Returns
    -------
    HyperspectralCube
        Smoothed hyperspectral cube.

    Raises
    ------
    ValueError
        If an unknown smoothing method is specified.

    Examples
    --------
    >>> cube2 = cube.preprocess.smooth(
    ...     method="savitzky_golay",
    ...     window_length=11,
    ...     polyorder=2,
    ... )

    >>> cube2 = cube.preprocess.smooth(
    ...     method="gaussian",
    ...     sigma=2,
    ... )
    """

    method = method.lower()

    if method not in _METHODS:
        supported = ", ".join(_METHODS.keys())
        raise ValueError(
            f"Unknown smoothing method '{method}'. " f"Supported methods are: {supported}."
        )

    return _METHODS[method](
        cube,
        **kwargs,
    )
