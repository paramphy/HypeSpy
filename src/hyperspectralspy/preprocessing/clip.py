"""
Intensity clipping routines for HyperspectralSpy.

This module provides clipping operations for HyperspectralCube objects.
"""

from __future__ import annotations

import numpy as np


def clip(
    cube,
    min=None,
    max=None,
):
    """
    Clip the intensity values of a hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    min : float, optional
        Lower clipping limit.
        Values smaller than this will be replaced by ``min``.

    max : float, optional
        Upper clipping limit.
        Values larger than this will be replaced by ``max``.

    Returns
    -------
    HyperspectralCube
        A new cube with clipped intensity values.

    Raises
    ------
    ValueError
        If both limits are None or if min > max.

    Examples
    --------
    Clip between 0 and 1

    >>> cube2 = cube.preprocess.clip(min=0, max=1)

    Clip only the upper limit

    >>> cube2 = cube.preprocess.clip(max=5000)

    Clip only the lower limit

    >>> cube2 = cube.preprocess.clip(min=0)
    """

    if min is None and max is None:
        raise ValueError(
            "At least one of 'min' or 'max' must be specified."
        )

    if (
        min is not None
        and max is not None
        and min > max
    ):
        raise ValueError(
            "'min' cannot be greater than 'max'."
        )

    new_cube = cube.copy()

    new_cube._data = np.clip(
        cube.data,
        a_min=min,
        a_max=max,
    )

    return new_cube