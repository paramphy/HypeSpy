"""
RGB visualization.

This module provides functionality for creating RGB composite images
from a HyperspectralCube.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def _normalize_channel(
    image,
    *,
    stretch=True,
    percentiles=(2, 98),
):
    """
    Normalize a single image channel to the range [0, 1].

    Parameters
    ----------
    image : ndarray
        Input image.

    stretch : bool, default=True
        Apply percentile contrast stretching.

    percentiles : tuple, default=(2, 98)
        Lower and upper percentiles.

    Returns
    -------
    ndarray
        Normalized image.
    """

    image = image.astype(np.float32)

    if stretch:

        low, high = np.percentile(image, percentiles)

        if high > low:
            image = np.clip(image, low, high)
            image = (image - low) / (high - low)
        else:
            image = np.zeros_like(image)

    else:

        minimum = image.min()
        maximum = image.max()

        if maximum > minimum:
            image = (image - minimum) / (maximum - minimum)
        else:
            image = np.zeros_like(image)

    return image


def _find_band_from_wavelength(
    cube,
    wavelength,
):
    """
    Find the nearest spectral band to a wavelength.

    Parameters
    ----------
    cube : HyperspectralCube

    wavelength : float

    Returns
    -------
    int
        Band index.
    """

    return int(
        np.argmin(
            np.abs(cube.wavelengths - wavelength)
        )
    )


def plot_rgb(
    cube,
    *,
    red=None,
    green=None,
    blue=None,
    stretch=True,
    percentiles=(2, 98),
    figsize=(8, 8),
    title=None,
    ax=None,
):
    """
    Display an RGB composite image.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    red, green, blue : int, optional
        Band indices.

    stretch : bool, default=True
        Apply percentile contrast stretching.

    percentiles : tuple, default=(2, 98)
        Contrast stretching percentiles.

    figsize : tuple, default=(8,8)
        Figure size.

    title : str, optional
        Plot title.

    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the RGB image.
    """

    # ----------------------------------------------------------
    # Automatic band selection
    # ----------------------------------------------------------

    if red is None or green is None or blue is None:

        if cube.wavelengths is not None:

            if red is None:
                red = _find_band_from_wavelength(cube, 650)

            if green is None:
                green = _find_band_from_wavelength(cube, 550)

            if blue is None:
                blue = _find_band_from_wavelength(cube, 450)

        else:

            if red is None:
                red = int(0.75 * cube.bands)

            if green is None:
                green = int(0.50 * cube.bands)

            if blue is None:
                blue = int(0.25 * cube.bands)

    # ----------------------------------------------------------
    # Validate bands
    # ----------------------------------------------------------

    for band in (red, green, blue):

        if band < 0 or band >= cube.bands:

            raise IndexError(
                f"Band index {band} is out of range "
                f"(0-{cube.bands-1})."
            )

    # ----------------------------------------------------------
    # Extract channels
    # ----------------------------------------------------------

    r = _normalize_channel(
        cube.band(red),
        stretch=stretch,
        percentiles=percentiles,
    )

    g = _normalize_channel(
        cube.band(green),
        stretch=stretch,
        percentiles=percentiles,
    )

    b = _normalize_channel(
        cube.band(blue),
        stretch=stretch,
        percentiles=percentiles,
    )

    rgb = np.dstack((r, g, b))

    # ----------------------------------------------------------
    # Plot
    # ----------------------------------------------------------

    created_axes = False

    if ax is None:

        _, ax = plt.subplots(figsize=figsize)

        created_axes = True

    ax.imshow(rgb)

    ax.set_xlabel("Sample")
    ax.set_ylabel("Line")

    if title is None:

        if cube.wavelengths is not None:

            title = (
                "RGB Composite\n"
                f"R:{cube.wavelengths[red]:.1f} nm   "
                f"G:{cube.wavelengths[green]:.1f} nm   "
                f"B:{cube.wavelengths[blue]:.1f} nm"
            )

        else:

            title = (
                "RGB Composite\n"
                f"R:{red}  G:{green}  B:{blue}"
            )

    ax.set_title(title)

    if created_axes:

        plt.tight_layout()

        plt.show()

    return ax