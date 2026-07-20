"""
Normalization routines for HyperspectralSpy.

This module provides intensity normalization methods for
HyperspectralCube objects.
"""

from __future__ import annotations

import numpy as np


def normalize(
    cube,
    method: str = "minmax",
    axis=None,
):
    """
    Normalize a hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    method : str, default="minmax"
        Normalization method.

        Supported methods are

        - "minmax"

    axis : None, int or tuple, optional

        Axis along which normalization is performed.

        Currently only ``None`` is implemented.

    Returns
    -------
    HyperspectralCube
        A normalized copy of the cube.

    Raises
    ------
    ValueError
        If an unsupported normalization method is supplied.

    NotImplementedError
        If an unsupported axis is supplied.

    Examples
    --------
    Normalize the entire cube

    >>> cube2 = cube.preprocess.normalize()

    Explicit method

    >>> cube2 = cube.preprocess.normalize(method="minmax")
    """

    if axis is not None:
        raise NotImplementedError(
            "Axis-based normalization is not implemented yet."
        )

    method = method.lower()

    if method == "minmax":
        return _minmax(cube)

    raise ValueError(
        f"Unknown normalization method '{method}'."
    )


def _minmax(cube):
    """
    Perform min-max normalization.

    The output values are scaled between 0 and 1.

    Parameters
    ----------
    cube : HyperspectralCube

    Returns
    -------
    HyperspectralCube
    """

    new_cube = cube.copy()

    data = cube.data.astype(np.float64)

    minimum = np.min(data)
    maximum = np.max(data)

    if minimum == maximum:
        new_cube._data = np.zeros_like(data)
        return new_cube

    normalized = (data - minimum) / (maximum - minimum)

    new_cube._data = normalized

    return new_cube