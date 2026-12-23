
"""Spectral correlation metrics."""

from __future__ import annotations

import numpy as np


def spectral_correlation(spectrum_a, spectrum_b, *, axis=-1):
    """Calculate Pearson correlation between two spectra.

    Constant spectra return NaN because their correlation is undefined.
    Supports individual spectra and broadcast-compatible spectral arrays.
    """
    a, b = np.broadcast_arrays(
        np.asarray(spectrum_a, dtype=np.float64),
        np.asarray(spectrum_b, dtype=np.float64),
    )

    if a.ndim == 0:
        raise ValueError("Spectra must have at least one dimension.")

    if a.shape[axis] < 2:
        raise ValueError("At least two spectral bands are required.")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Input spectra must contain only finite values.")

    a_centered = a - np.mean(a, axis=axis, keepdims=True)
    b_centered = b - np.mean(b, axis=axis, keepdims=True)

    numerator = np.sum(a_centered * b_centered, axis=axis)

    denominator = np.sqrt(
        np.sum(a_centered**2, axis=axis)
        * np.sum(b_centered**2, axis=axis)
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full(np.shape(numerator), np.nan),
        where=denominator > 0,
    )
