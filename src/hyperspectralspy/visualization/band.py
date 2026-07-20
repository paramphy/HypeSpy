"""
Band visualization.

This module provides functionality for displaying a single spectral
band from a HyperspectralCube.
"""

from __future__ import annotations

import matplotlib.pyplot as plt


def plot_band(
    cube,
    band: int,
    *,
    cmap: str = "gray",
    figsize=(8, 6),
    colorbar: bool = True,
    title: str | None = None,
    ax=None,
):
    """
    Plot a single spectral band.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    band : int
        Spectral band index.

    cmap : str, default="gray"
        Matplotlib colormap.

    figsize : tuple, default=(8, 6)
        Figure size.

    colorbar : bool, default=True
        Display a colorbar.

    title : str, optional
        Custom plot title.

    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the image.
    """

    if band < 0 or band >= cube.bands:
        raise IndexError(
            f"Band index {band} is out of range "
            f"(0-{cube.bands - 1})."
        )

    image = cube.band(band)

    created_axes = False

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
        created_axes = True

    im = ax.imshow(
        image,
        cmap=cmap,
        origin="upper",
    )

    if title is None:
        if cube.wavelengths is not None:
            wavelength = cube.wavelengths[band]
            title = f"Band {band} ({wavelength:.2f} nm)"
        else:
            title = f"Band {band}"

    ax.set_title(title)

    ax.set_xlabel("Sample")

    ax.set_ylabel("Line")

    if colorbar:
        plt.colorbar(im, ax=ax)

    if created_axes:
        plt.tight_layout()
        plt.show()

    return ax