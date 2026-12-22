"""
Resize a hyperspectral cube.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from hypespy.core.cube import HyperspectralCube


def resize(
    cube: HyperspectralCube,
    lines: int,
    samples: int,
    interpolation: str = "linear",
) -> HyperspectralCube:
    """
    Resize the spatial dimensions of a hyperspectral cube.

    Parameters
    ----------
    cube
        Input hyperspectral cube.

    lines
        Number of output lines (height).

    samples
        Number of output samples (width).

    interpolation
        Interpolation method.

        Supported values are

        - ``"nearest"``
        - ``"linear"``
        - ``"cubic"``
        - ``"area"``
        - ``"lanczos"``

    Returns
    -------
    HyperspectralCube
        Resized hyperspectral cube.

    Raises
    ------
    ValueError
        If an invalid interpolation method is specified.

    ValueError
        If output dimensions are not positive.
    """

    if lines <= 0:
        raise ValueError("'lines' must be greater than zero.")

    if samples <= 0:
        raise ValueError("'samples' must be greater than zero.")

    import cv2

    interpolation_methods = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    interpolation = interpolation.lower()

    if interpolation not in interpolation_methods:
        raise ValueError(
            f"Unknown interpolation '{interpolation}'. "
            f"Supported methods are: {list(interpolation_methods.keys())}"
        )

    bands = cube.shape[2]

    resized = np.empty(
        (lines, samples, bands),
        dtype=cube.data.dtype,
    )

    interp = interpolation_methods[interpolation]

    for band in range(bands):

        resized[:, :, band] = cv2.resize(
            cube.data[:, :, band],
            (samples, lines),  # OpenCV uses (width, height)
            interpolation=interp,
        )

    return HyperspectralCube(
        data=resized,
        wavelengths=cube.wavelengths,
        metadata=cube.metadata.copy(),
        name=cube.name,
    )
