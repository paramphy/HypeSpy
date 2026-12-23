"""Plots for reflectance fringe-detection diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_fringe_detection(result, *, title="Reflectance fringe detection", figsize=(9, 5)):
    """Plot original reflectance, detected extrema, and non-extrapolated envelopes."""
    fig, ax = plt.subplots(figsize=figsize)
    wavelength = result.wavelengths_nm
    ax.plot(wavelength, result.reflectance, color="0.25", lw=1.3,
            label="Original reflectance")
    if not np.allclose(result.detection_reflectance, result.reflectance, equal_nan=True):
        ax.plot(wavelength, result.detection_reflectance, color="steelblue", lw=1.0,
                alpha=0.8, label="Detection signal")
    if result.maxima_indices.size:
        ax.scatter(result.maxima_wavelengths_nm, result.maxima_reflectance,
                   marker="^", color="darkred", s=36, label="Maxima", zorder=3)
    if result.minima_indices.size:
        ax.scatter(result.minima_wavelengths_nm, result.minima_reflectance,
                   marker="v", color="darkblue", s=36, label="Minima", zorder=3)
    if np.isfinite(result.upper_envelope).any():
        ax.plot(wavelength, result.upper_envelope, color="red", ls="--",
                lw=1.2, label="Upper envelope")
    if np.isfinite(result.lower_envelope).any():
        ax.plot(wavelength, result.lower_envelope, color="blue", ls="--",
                lw=1.2, label="Lower envelope")
    ax.set(title=title, xlabel="Wavelength (nm)", ylabel="Reflectance")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig, ax
