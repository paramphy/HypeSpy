
"""Spatial ROI extraction for HyperspectralCube."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ROIResult:
    label: str
    mask: np.ndarray
    mean_spectrum: np.ndarray
    pixel_count: int
    center: tuple[float, float]
    size: tuple[float, float]
    angle_deg: float


def extract_roi(
    cube,
    *,
    center,
    size,
    angle_deg=0.0,
    label="ROI",
    film_mask=None,
    coordinates="pixel",
    pixel_size_mm=None,
    origin_pixel_xy=None,
    x_direction=1,
    y_direction=1,
):
    """
    Extract a rotated rectangular ROI.

    Pixel coordinates:
        center = (column, row)
        size = (width_pixels, height_pixels)

    Physical coordinates:
        center = (x_mm, y_mm)
        size = (width_mm, height_mm)

    origin_pixel_xy defines the pixel corresponding to physical (0, 0).
    """

    data = np.asarray(cube.data, dtype=float)
    height, width, _ = data.shape

    cx, cy = map(float, center)
    sx, sy = map(float, size)

    if sx <= 0 or sy <= 0:
        raise ValueError("ROI dimensions must be positive.")

    if film_mask is None:
        valid_film = np.ones((height, width), dtype=bool)
    else:
        valid_film = np.asarray(film_mask, dtype=bool)

        if valid_film.shape != (height, width):
            raise ValueError("film_mask shape does not match cube.")

    rows, cols = np.mgrid[:height, :width]

    if coordinates == "pixel":

        dx = cols - cx
        dy = rows - cy

    elif coordinates == "physical":

        if pixel_size_mm is None or pixel_size_mm <= 0:
            raise ValueError(
                "A positive pixel_size_mm is required."
            )

        if origin_pixel_xy is None:
            raise ValueError(
                "origin_pixel_xy is required for physical coordinates."
            )

        origin_col, origin_row = origin_pixel_xy

        x_mm = (
            (cols - origin_col)
            * pixel_size_mm
            * x_direction
        )

        y_mm = (
            -(rows - origin_row)
            * pixel_size_mm
            * y_direction
        )

        dx = x_mm - cx
        dy = y_mm - cy

    else:
        raise ValueError(
            "coordinates must be 'pixel' or 'physical'."
        )

    angle = np.deg2rad(angle_deg)

    local_x = dx * np.cos(angle) + dy * np.sin(angle)
    local_y = -dx * np.sin(angle) + dy * np.cos(angle)

    roi_mask = (
        (np.abs(local_x) <= sx / 2)
        & (np.abs(local_y) <= sy / 2)
        & valid_film
    )

    roi_mask &= np.all(np.isfinite(data), axis=2)

    count = int(roi_mask.sum())

    if count == 0:
        raise ValueError(
            f"ROI '{label}' contains no valid pixels."
        )

    spectrum = np.mean(data[roi_mask], axis=0)

    return ROIResult(
        label=label,
        mask=roi_mask,
        mean_spectrum=spectrum,
        pixel_count=count,
        center=(cx, cy),
        size=(sx, sy),
        angle_deg=float(angle_deg),
    )
