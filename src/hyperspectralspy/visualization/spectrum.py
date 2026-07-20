"""
Spectrum visualization.

This module provides functionality for plotting the spectral signature
of a single pixel from a HyperspectralCube.
"""

from __future__ import annotations

import matplotlib.pyplot as plt


def plot_spectrum(
    cube,
    line: int,
    sample: int,
    *,
    figsize=(8, 5),
    title: str | None = None,
    color="tab:blue",
    linewidth=2,
    grid=True,
    label=None,
    ax=None,
):
    """
    Plot the spectrum of a single pixel.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    line : int
        Pixel row.

    sample : int
        Pixel column.

    figsize : tuple, default=(8, 5)
        Figure size.

    title : str, optional
        Plot title.

    color : str, default="tab:blue"
        Line color.

    linewidth : float, default=2
        Width of the plotted line.

    grid : bool, default=True
        Display grid.

    label : str, optional
        Legend label.

    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the spectrum.
    """

    if line < 0 or line >= cube.lines:
        raise IndexError(
            f"Line index {line} is out of range "
            f"(0-{cube.lines-1})."
        )

    if sample < 0 or sample >= cube.samples:
        raise IndexError(
            f"Sample index {sample} is out of range "
            f"(0-{cube.samples-1})."
        )

    spectrum = cube.spectrum(line, sample)

    if cube.wavelengths is not None:
        x = cube.wavelengths
        xlabel = "Wavelength (nm)"
    else:
        x = range(cube.bands)
        xlabel = "Band"

    created_axes = False

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
        created_axes = True

    ax.plot(
        x,
        spectrum,
        color=color,
        linewidth=linewidth,
        label=label,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Intensity")

    if title is None:
        title = f"Spectrum at ({line}, {sample})"

    ax.set_title(title)

    if grid:
        ax.grid(True, alpha=0.3)

    if label is not None:
        ax.legend()

    if created_axes:
        plt.tight_layout()
        plt.show()

    return ax