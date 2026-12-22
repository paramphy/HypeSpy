
"""Spectral Angle Mapper metrics."""

from __future__ import annotations

import numpy as np


def spectral_angle(
    spectrum_a,
    spectrum_b,
    *,
    axis=-1,
    degrees=True,
):
    """Calculate the angle between two spectral vectors.

    Zero-norm spectra return NaN.
    """
    a, b = np.broadcast_arrays(
        np.asarray(spectrum_a, dtype=np.float64),
        np.asarray(spectrum_b, dtype=np.float64),
    )

    if a.ndim == 0:
        raise ValueError("Spectra must have at least one dimension.")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Input spectra must contain only finite values.")

    dot = np.sum(a * b, axis=axis)

    norm_product = (
        np.linalg.norm(a, axis=axis)
        * np.linalg.norm(b, axis=axis)
    )

    cosine = np.divide(
        dot,
        norm_product,
        out=np.full(np.shape(dot), np.nan),
        where=norm_product > 0,
    )

    angles = np.arccos(np.clip(cosine, -1.0, 1.0))

    return np.degrees(angles) if degrees else angles
