"""Plot two-dimensional analysis maps."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_map(image, *, title="Spatial map", cbar_label="Value", cmap="viridis",
             figsize=(8, 6), origin="upper", ax=None):
    """Plot a 2-D array using the package's common spatial-map style."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional array.")
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    shown = ax.imshow(image, cmap=cmap, origin=origin)
    ax.set(title=title, xlabel="Sample / column (pixel)", ylabel="Line / row (pixel)")
    fig.colorbar(shown, ax=ax, label=cbar_label)
    if created:
        fig.tight_layout()
    return fig, ax
