"""
Flip a hyperspectral cube horizontally or vertically.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def flip(
    cube: HyperspectralCube,
    direction: str,
) -> HyperspectralCube:
    """
    Flip a hyperspectral cube.

    Parameters
    ----------
    cube
        Input hyperspectral cube.

    direction
        Flip direction.

        - ``"horizontal"`` : Flip left ↔ right.
        - ``"vertical"`` : Flip top ↕ bottom.
        - ``"both"`` : Flip horizontally and vertically.

    Returns
    -------
    HyperspectralCube
        Flipped hyperspectral cube.

    Raises
    ------
    ValueError
        If an invalid flip direction is provided.

    Examples
    --------
    >>> cube2 = cube.preprocess.flip("horizontal")

    >>> cube2 = cube.preprocess.flip("vertical")

    >>> cube2 = cube.preprocess.flip("both")
    """

    direction = direction.lower()

    flip_codes = {
        "vertical": 0,
        "horizontal": 1,
        "both": -1,
    }

    if direction not in flip_codes:
        raise ValueError("direction must be one of " "'horizontal', 'vertical', or 'both'.")

    flipped = cv2.flip(
        cube.data,
        flip_codes[direction],
    )

    return cube._new_from_data(flipped)
