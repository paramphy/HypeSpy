"""
Visualization module for HyperspectralSpy.

This module provides visualization utilities for hyperspectral data,
including:

- Spectral band visualization
- RGB composite generation
- Spectral plotting
- Future visualization tools

The primary interface is the CubePlotter class, which is accessed
through:

>>> cube.plot.band(...)
>>> cube.plot.rgb(...)
>>> cube.plot.spectrum(...)
"""

from .plotter import CubePlotter
import matplotlib.pyplot as plt


def close_figure(figure):
    """Close a figure created by HyperspectralSpy's plotting API."""
    plt.close(figure)

__all__ = [
    "CubePlotter",
    "close_figure",
]
