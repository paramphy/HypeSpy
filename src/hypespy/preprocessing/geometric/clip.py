"""
Clip intensity values of a hyperspectral cube.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:

    from hyperspectralspy.core.cube import HyperspectralCube


def clip(
    cube: HyperspectralCube,
    min: float | int | None = None,
    max: float | int | None = None,
) -> HyperspectralCube:
    """
    Clip the intensity values of a hyperspectral cube.

    Parameters
    ----------
    cube
        Input hyperspectral cube.

    min
        Minimum allowed intensity. Values below this threshold
        are set to ``min``.
        If None, no lower clipping is performed.

    max
        Maximum allowed intensity. Values above this threshold
        are set to ``max``.
        If None, no upper clipping is performed.

    Returns
    -------
    HyperspectralCube
        New cube with clipped intensity values.

    Raises
    ------
    ValueError
        If both ``min`` and ``max`` are None.

    ValueError
        If ``min`` is larger than ``max``.

    Examples
    --------
    >>> clipped = cube.preprocess.clip(min=0)

    >>> clipped = cube.preprocess.clip(max=4095)

    >>> clipped = cube.preprocess.clip(min=100, max=2000)
    """

    if min is None and max is None:
        raise ValueError("At least one of 'min' or 'max' must be specified.")

    if min is not None and max is not None and min > max:
        raise ValueError("'min' must be smaller than or equal to 'max'.")

    clipped_data = np.clip(
        cube.data,
        a_min=min,
        a_max=max,
    )

    return cube._new_from_data(clipped_data)
