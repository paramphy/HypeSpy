"""
Spectral normalization dispatcher.
"""

from __future__ import annotations

from .area import area
from .max import max_normalize
from .minmax import minmax
from .vector import vector

_METHODS = {"minmax": minmax, "max": max_normalize, "vector": vector, "area": area}


def normalize(cube, method: str = "minmax", **kwargs):
    """
    Normalize the spectra of a hyperspectral cube.

    The normalization is applied independently to each pixel spectrum while
    preserving the spatial dimensions of the cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    method : str, default="minmax"
        Spectral normalization algorithm.

    **kwargs
        Additional keyword arguments passed to the selected normalization
        algorithm.

    Returns
    -------
    HyperspectralCube
        Normalized hyperspectral cube.

    Raises
    ------
    ValueError
        If an unsupported normalization method is specified.
    """

    method = method.lower()

    if method not in _METHODS:
        supported = ", ".join(_METHODS.keys())
        raise ValueError(
            f"Unknown normalization method '{method}'. " f"Supported methods are: {supported}."
        )

    return _METHODS[method](cube, **kwargs)
