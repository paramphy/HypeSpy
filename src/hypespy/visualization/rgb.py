"""
RGB visualization.

This module provides functionality for creating RGB composite images
from a HyperspectralCube.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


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

        finite = np.isfinite(image)
        if not finite.any():
            return np.zeros_like(image)
        low, high = np.nanpercentile(image, percentiles)

        if high > low:
            image = np.clip(image, low, high)
            image = (image - low) / (high - low)
        else:
            image = np.zeros_like(image)

    else:

        finite = np.isfinite(image)
        if not finite.any():
            return np.zeros_like(image)
        minimum = np.nanmin(image)
        maximum = np.nanmax(image)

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

    return int(np.argmin(np.abs(cube.wavelengths - wavelength)))


def make_rgb_image(
    cube,
    *,
    red=None,
    green=None,
    blue=None,
    stretch=True,
    percentiles=(2, 98),
):
    """Return a contrast-stretched RGB image and its selected band indices."""
    if red is None:
        red = _find_band_from_wavelength(cube, 650) if cube.wavelengths is not None else int(.75*cube.bands)
    if green is None:
        green = _find_band_from_wavelength(cube, 550) if cube.wavelengths is not None else int(.50*cube.bands)
    if blue is None:
        blue = _find_band_from_wavelength(cube, 450) if cube.wavelengths is not None else int(.25*cube.bands)
    for band in (red, green, blue):
        if band < 0 or band >= cube.bands:
            raise IndexError(f"Band index {band} is out of range (0-{cube.bands-1}).")
    channels = [
        _normalize_channel(cube.band(band), stretch=stretch, percentiles=percentiles)
        for band in (red, green, blue)
    ]
    rgb = np.dstack(channels)
    rgb[~np.all(np.isfinite(rgb), axis=2)] = 0
    return rgb, (red, green, blue)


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

    rgb, (red, green, blue) = make_rgb_image(
        cube, red=red, green=green, blue=blue,
        stretch=stretch, percentiles=percentiles,
    )

    # ----------------------------------------------------------
    # Plot
    # ----------------------------------------------------------

    created_axes = False

    if ax is None:

        fig, ax = plt.subplots(figsize=figsize)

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

            title = "RGB Composite\n" f"R:{red}  G:{green}  B:{blue}"

    ax.set_title(title)

    if created_axes:

        plt.tight_layout()

        # plt.show()

    return fig, ax
