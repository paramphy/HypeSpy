"""
Rotate a hyperspectral cube.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from hypespy.core.cube import HyperspectralCube


def rotate(
    cube: HyperspectralCube,
    angle: float,
    keep_size: bool = True,
    interpolation: int | None = None,
    border_mode: int | None = None,
    border_value: float = 0,
) -> HyperspectralCube:
    """
    Rotate a hyperspectral cube.

    Parameters
    ----------
    cube
        Input hyperspectral cube.

    angle
        Rotation angle in degrees.
        Positive values rotate counter-clockwise.

    keep_size
        If True, the output has the same spatial dimensions
        as the input cube.

    interpolation
        OpenCV interpolation method.

    border_mode
        OpenCV border mode.

    border_value
        Constant value used when ``border_mode`` is
        ``cv2.BORDER_CONSTANT``.

    Returns
    -------
    HyperspectralCube
        Rotated hyperspectral cube.
    """

    # Import lazily to avoid the core -> preprocessing -> geometry cycle.
    from hypespy.core import HyperspectralCube

    angle = angle % 360

    # ----------------------------------------------------------
    # Fast rotations using NumPy
    # ----------------------------------------------------------

    if angle == 0:
        rotated = cube.data.copy()

    elif angle == 90:
        rotated = np.rot90(cube.data, k=1, axes=(0, 1))

    elif angle == 180:
        rotated = np.rot90(cube.data, k=2, axes=(0, 1))

    elif angle == 270:
        rotated = np.rot90(cube.data, k=3, axes=(0, 1))

    # ----------------------------------------------------------
    # Arbitrary rotation using OpenCV
    # ----------------------------------------------------------

    else:
        import cv2

        if interpolation is None:
            interpolation = cv2.INTER_LINEAR
        if border_mode is None:
            border_mode = cv2.BORDER_CONSTANT

        lines, samples, bands = cube.shape

        center = (samples / 2, lines / 2)

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0,
        )

        if keep_size:
            out_lines = lines
            out_samples = samples

        else:

            cos = abs(matrix[0, 0])
            sin = abs(matrix[0, 1])

            out_samples = int(lines * sin + samples * cos)
            out_lines = int(lines * cos + samples * sin)

            matrix[0, 2] += out_samples / 2 - center[0]
            matrix[1, 2] += out_lines / 2 - center[1]

        rotated = np.empty(
            (out_lines, out_samples, bands),
            dtype=cube.data.dtype,
        )

        for band in range(bands):

            rotated[:, :, band] = cv2.warpAffine(
                cube.data[:, :, band],
                matrix,
                (out_samples, out_lines),
                flags=interpolation,
                borderMode=border_mode,
                borderValue=border_value,
            )

    return HyperspectralCube(
        data=rotated,
        wavelengths=cube.wavelengths,
        metadata=cube.metadata.copy(),
        name=cube.name,
    )
