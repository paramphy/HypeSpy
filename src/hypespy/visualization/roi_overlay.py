"""Diagnostic plot for film masks and configured rectangular ROIs."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


def plot_roi_overlay(
    cube,
    circle_result,
    rois,
    *,
    pixel_size_mm,
    origin_pixel_xy=None,
    x_direction=1,
    y_direction=1,
    figsize=(9, 8),
    title="Film mask and configured ROIs",
):
    """Draw a film mask boundary and physical-coordinate ROI rectangles.

    Each ROI is a mapping with ``label``, ``center_mm``, ``size_mm`` and
    optional ``angle_deg`` keys. Coordinates follow ``spatial.roi``.
    """
    pixel_size_mm = float(pixel_size_mm)
    if not np.isfinite(pixel_size_mm) or pixel_size_mm <= 0:
        raise ValueError("pixel_size_mm must be finite and positive.")
    ox, oy = circle_result.center_xy if origin_pixel_xy is None else origin_pixel_xy
    x_direction, y_direction = int(x_direction), int(y_direction)
    if x_direction not in (-1, 1) or y_direction not in (-1, 1):
        raise ValueError("x_direction and y_direction must be -1 or 1.")

    image = circle_result.reference_image
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image, origin="upper")
    overlay = np.zeros((*circle_result.mask.shape, 4), dtype=float)
    overlay[circle_result.mask] = (0.1, 0.85, 0.2, 0.18)
    ax.imshow(overlay, origin="upper")
    cx, cy = circle_result.center_xy
    radius = getattr(circle_result, "radius", None)
    if radius is None:
        ax.contour(circle_result.mask.astype(float), levels=[0.5], colors="red", linewidths=1.8)
        ax.plot([], [], color="red", lw=1.8, label="Manual film boundary")
    else:
        theta = np.linspace(0, 2*np.pi, 500)
        ax.plot(cx + radius*np.cos(theta), cy + radius*np.sin(theta),
                color="red", lw=1.8, label="Fitted film boundary")
    ax.plot(ox, oy, "c+", ms=10, mew=2, label="Physical origin")

    roi_centres = []
    for roi in rois:
        rx, ry = map(float, roi["center_mm"])
        sx, sy = map(float, roi["size_mm"])
        angle = np.deg2rad(float(roi.get("angle_deg", 0)))
        col = ox + x_direction*rx/pixel_size_mm
        row = oy - y_direction*ry/pixel_size_mm
        roi_centres.append((col, row))
        local = np.array([[-sx/2,-sy/2], [sx/2,-sy/2],
                          [sx/2,sy/2], [-sx/2,sy/2]])
        dx = local[:,0]*np.cos(angle) - local[:,1]*np.sin(angle)
        dy = local[:,0]*np.sin(angle) + local[:,1]*np.cos(angle)
        cols = col + x_direction*dx/pixel_size_mm
        rows = row - y_direction*dy/pixel_size_mm
        ax.add_patch(Polygon(np.column_stack((cols, rows)), closed=True,
                             fill=False, edgecolor="yellow", linewidth=1.2))
        ax.plot(col, row, "o", color="cyan", ms=3)
        ax.text(col, row, str(roi["label"]), color="white", fontsize=8,
                ha="center", va="center",
                bbox={"facecolor":"black", "alpha":.65, "pad":1})

    if len(roi_centres) > 1:
        roi_centres.sort(key=lambda point: point[0] + point[1])
        ax.plot([point[0] for point in roi_centres],
                [point[1] for point in roi_centres], "c--", lw=1.2,
                label="Rotated ROI placement axis")

    ax.set(title=title, xlabel="Sample / column (pixel)", ylabel="Line / row (pixel)")
    ax.set_xlim(-.5, cube.samples-.5)
    ax.set_ylim(cube.lines-.5, -.5)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig, ax
