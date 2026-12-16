"""Distribution plots for finite analysis results."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def distribution_histogram(values, *, bins="fd"):
    """Return bin centers, probability densities, and counts for finite data."""
    data = np.asarray(values, dtype=float).ravel()
    data = data[np.isfinite(data)]
    if data.size == 0:
        return np.array([]), np.array([]), np.array([])
    density, edges = np.histogram(data, bins=bins, density=True)
    counts, _ = np.histogram(data, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, density, counts


def plot_distribution(values, *, bins="fd", title="Value distribution",
                     xlabel="Value", ylabel="Probability density", figsize=(8, 5)):
    """Plot the probability-density curve of finite values.

    Returns the Matplotlib figure and axes. If there are no finite values, the
    axes show an explicit empty-data message instead of raising.
    """
    centers, density, counts = distribution_histogram(values, bins=bins)
    fig, ax = plt.subplots(figsize=figsize)
    if counts.size == 0:
        ax.text(0.5, 0.5, "No valid values", ha="center", va="center",
                transform=ax.transAxes)
    else:
        ax.plot(centers, density, color="navy", linewidth=1.8)
        ax.fill_between(centers, density, color="steelblue", alpha=0.22)
        ax.text(0.98, 0.95, f"n = {int(counts.sum()):,}", ha="right", va="top",
                transform=ax.transAxes)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig, ax
