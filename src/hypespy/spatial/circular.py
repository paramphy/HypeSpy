
"""Automatic circular film detection for hyperspectral images."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class CircularFilmResult:
    mask: np.ndarray
    center_xy: tuple[float, float]
    radius: float
    area_pixels: int
    reference_image: np.ndarray
    threshold: float


def _otsu_threshold(image, bins=256):
    values = image[np.isfinite(image)]

    if values.size == 0:
        raise ValueError("Reference image contains no finite pixels.")

    hist, edges = np.histogram(values, bins=bins)
    probability = hist.astype(float) / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2

    weight1 = np.cumsum(probability)
    weight2 = 1.0 - weight1

    mean1 = np.cumsum(probability * centers)
    mean_total = mean1[-1]

    mean2 = np.divide(
        mean_total - mean1,
        weight2,
        out=np.zeros_like(mean1),
        where=weight2 > 0,
    )

    variance = weight1 * weight2 * (mean1 - mean2) ** 2
    return float(centers[np.argmax(variance)])


def _fit_circle(mask):
    """Algebraic least-squares circle fit to a binary object's boundary."""

    boundary = mask & ~ndimage.binary_erosion(mask)

    rows, cols = np.nonzero(boundary)

    if len(rows) < 20:
        raise ValueError("Too few boundary pixels for circle fitting.")

    x = cols.astype(float)
    y = rows.astype(float)

    # x² + y² + A*x + B*y + C = 0
    if len(x) > 20000:
        indices = np.linspace(0, len(x)-1, 20000).astype(int)
        x, y = x[indices], y[indices]
    # Use a geometric radial fit with Huber weights so a notch or a few
    # bright artifacts do not pull the centre as strongly as algebraic LS.
    cx, cy = float(np.median(x)), float(np.median(y))
    radius = float(np.median(np.hypot(x-cx, y-cy)))
    for _ in range(30):
        distance = np.maximum(np.hypot(x-cx, y-cy), 1e-9)
        residual = distance-radius
        scale = 1.4826*np.median(np.abs(residual-np.median(residual)))
        if scale < 1e-6:
            break
        cutoff = 1.345*scale
        weights = np.minimum(1.0, cutoff/np.maximum(np.abs(residual), 1e-12))
        jacobian = np.column_stack(((cx-x)/distance, (cy-y)/distance,
                                    -np.ones_like(distance)))
        root_weight = np.sqrt(weights)
        delta = np.linalg.lstsq(jacobian*root_weight[:, None],
                                -residual*root_weight, rcond=None)[0]
        cx += float(delta[0]); cy += float(delta[1]); radius += float(delta[2])
        if np.linalg.norm(delta) < 1e-3:
            break
    residual = np.abs(np.hypot(x-cx, y-cy)-radius)
    return float(cx), float(cy), float(radius), float(np.median(residual))


def _refine_circle_on_rgb_edge(image, cx, cy, radius):
    """Refine a circle by maximizing inward-to-outward RGB contrast."""
    angles = np.linspace(0, 2*np.pi, 720, endpoint=False)

    def score(candidate_x, candidate_y, candidate_r):
        if (candidate_x-candidate_r < 0 or candidate_y-candidate_r < 0
                or candidate_x+candidate_r >= image.shape[1]
                or candidate_y+candidate_r >= image.shape[0]):
            return -np.inf
        inside_r, outside_r = candidate_r-4.0, candidate_r+4.0
        inside_y = candidate_y + inside_r*np.sin(angles)
        inside_x = candidate_x + inside_r*np.cos(angles)
        outside_y = candidate_y + outside_r*np.sin(angles)
        outside_x = candidate_x + outside_r*np.cos(angles)
        inside = ndimage.map_coordinates(image, [inside_y, inside_x], order=1, mode="nearest")
        outside = ndimage.map_coordinates(image, [outside_y, outside_x], order=1, mode="nearest")
        return float(np.mean(inside-outside))

    best = (score(cx, cy, radius), cx, cy, radius)
    for step_xy, step_r, extent_xy, extent_r in ((10, 5, 50, 50), (2, 1, 10, 10)):
        base_score, base_x, base_y, base_r = best
        xs = np.arange(base_x-extent_xy, base_x+extent_xy+0.1, step_xy)
        ys = np.arange(base_y-extent_xy, base_y+extent_xy+0.1, step_xy)
        radii = np.arange(max(10, base_r-extent_r), base_r+extent_r+0.1, step_r)
        for candidate_y in ys:
            for candidate_x in xs:
                for candidate_r in radii:
                    value = score(candidate_x, candidate_y, candidate_r)
                    if value > best[0]:
                        best = (value, candidate_x, candidate_y, candidate_r)
    return float(best[1]), float(best[2]), float(best[3]), float(best[0])


def detect_circular_film(
    cube,
    *,
    band_index=None,
    wavelength_nm=None,
    reference="band",
    polarity="auto",
    min_area_fraction=0.05,
    max_area_fraction=0.95,
    closing_iterations=2,
):
    """
    Detect a circular film and return a fitted circular mask.

    Parameters
    ----------
    cube : HyperspectralCube
    band_index : int, optional
        Spectral band used as the reference image.
    wavelength_nm : float, optional
        Nearest wavelength is selected.
    reference : {"band", "mean"}
        Use a single band or mean image.
    polarity : {"auto", "bright", "dark"}
        Whether the film is brighter or darker than its background.
    min_area_fraction, max_area_fraction : float
        Permitted fraction of image occupied by the film.
    """

    data = np.asarray(cube.data, dtype=float)

    if wavelength_nm is not None:
        if cube.wavelengths is None:
            raise ValueError("Cube wavelengths are required.")

        band_index = int(
            np.argmin(np.abs(cube.wavelengths - wavelength_nm))
        )

    rgb_image = None
    channel_indices = None
    if reference == "band":
        if band_index is None:
            raise ValueError("Specify band_index or wavelength_nm.")

        image = data[:, :, band_index]

    elif reference == "mean":
        image = np.nanmean(data, axis=2)

    elif reference == "rgb":
        if cube.wavelengths is None:
            raise ValueError("RGB boundary detection requires calibrated wavelengths.")
        from hyperspectralspy.visualization.rgb import make_rgb_image
        channel_indices = tuple(
            int(np.argmin(np.abs(cube.wavelengths - wavelength)))
            for wavelength in (650.0, 550.0, 450.0)
        )
        rgb_image, _ = make_rgb_image(
            cube, red=channel_indices[0], green=channel_indices[1],
            blue=channel_indices[2], stretch=True, percentiles=(1, 99),
        )
        image = rgb_image

    else:
        raise ValueError("reference must be 'band', 'mean' or 'rgb'.")

    if reference == "rgb":
        finite = np.all(np.isfinite(image), axis=2)
        height, width, _ = image.shape
        edge = max(1, int(round(min(height, width)*0.05)))
        border = np.zeros((height, width), dtype=bool)
        border[:edge] = True
        border[-edge:] = True
        border[:, :edge] = True
        border[:, -edge:] = True
        if not (border & finite).any():
            raise ValueError("RGB reference contains no finite border pixels.")
        background = np.median(image[border & finite], axis=0)
        image = np.sqrt(np.sum((image-background[None, None, :])**2, axis=2))
        finite &= np.isfinite(image)
        border_values = image[border & finite]
        border_median = float(np.median(border_values))
        border_mad = float(np.median(np.abs(border_values-border_median)))
        foreground_floor = 0.08*float(np.percentile(image[finite], 99))
        threshold = max(border_median + 6*1.4826*border_mad, foreground_floor)
    else:
        finite = np.isfinite(image)

    if not finite.any():
        raise ValueError("Reference image contains no finite values.")

    if reference != "rgb":
        fill_value = np.nanmedian(image)
        image = np.where(finite, image, fill_value)

    if reference != "rgb":
        threshold = _otsu_threshold(image)

    if polarity == "auto":
        polarities = ("bright", "dark")
    elif polarity in ("bright", "dark"):
        polarities = (polarity,)
    else:
        raise ValueError("polarity must be auto, bright or dark.")

    image_size = image.size
    candidates = []

    for direction in polarities:

        binary = (
            image > threshold
            if direction == "bright"
            else image < threshold
        )

        binary &= finite

        binary = ndimage.binary_closing(
            binary,
            iterations=closing_iterations,
        )

        binary = ndimage.binary_fill_holes(binary)

        labels, count = ndimage.label(binary)

        if count == 0:
            continue

        objects = ndimage.find_objects(labels)

        for label, slices in enumerate(objects, start=1):

            if slices is None:
                continue

            component = labels[slices] == label

            area = int(component.sum())
            fraction = area / image_size

            if not min_area_fraction <= fraction <= max_area_fraction:
                continue

            # Reject components connected to the image boundary.
            touches_edge = (
                slices[0].start == 0
                or slices[0].stop == image.shape[0]
                or slices[1].start == 0
                or slices[1].stop == image.shape[1]
            )

            if touches_edge:
                continue

            full_component = np.zeros(image.shape, dtype=bool)
            full_component[slices] = component

            try:
                cx, cy, radius, fit_error = _fit_circle(full_component)
            except ValueError:
                continue

            # Prefer large, approximately circular objects.
            circular_mask = (
                (np.arange(image.shape[1])[None, :] - cx) ** 2
                + (np.arange(image.shape[0])[:, None] - cy) ** 2
                <= radius**2
            )

            overlap = np.logical_and(
                circular_mask, full_component
            ).sum()

            union = np.logical_or(
                circular_mask, full_component
            ).sum()

            circularity_score = overlap / max(union, 1)

            candidates.append(
                (
                    area * circularity_score / (1.0 + fit_error**2),
                    full_component,
                    cx,
                    cy,
                    radius,
                )
            )

    if not candidates:
        raise RuntimeError(
            "No suitable circular film detected. "
            "Try another reference wavelength or specify polarity."
        )

    _, component, cx, cy, radius = max(
        candidates, key=lambda item: item[0]
    )

    if reference == "rgb":
        cx, cy, radius, _ = _refine_circle_on_rgb_edge(image, cx, cy, radius)

    rows, cols = np.ogrid[:image.shape[0], :image.shape[1]]

    mask = (
        (cols - cx) ** 2 + (rows - cy) ** 2 <= radius**2
    )

    return CircularFilmResult(
        mask=mask,
        center_xy=(cx, cy),
        radius=radius,
        area_pixels=int(mask.sum()),
        reference_image=rgb_image if reference == "rgb" else image,
        threshold=threshold,
    )
