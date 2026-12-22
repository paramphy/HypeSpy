
"""Spectral distance metrics."""

from __future__ import annotations

import numpy as np


def euclidean_distance(spectrum_a, spectrum_b, *, axis=-1):
    """Calculate Euclidean distance between spectral vectors."""

    a, b = np.broadcast_arrays(
        np.asarray(spectrum_a, dtype=np.float64),
        np.asarray(spectrum_b, dtype=np.float64),
    )

    if a.ndim == 0:
        raise ValueError("Spectra must have at least one dimension.")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Input spectra must contain only finite values.")

    return np.linalg.norm(a - b, axis=axis)
