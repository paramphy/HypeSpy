"""Optical-quantity transforms for reflectance analysis."""

from __future__ import annotations

import numpy as np


def reflectance_to_pseudo_absorbance(reflectance):
    """Convert positive reflectance to ``-log10(R)``; invalid values become NaN."""
    values = np.asarray(reflectance, dtype=float)
    result = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values) & (values > 0)
    result[valid] = -np.log10(values[valid])
    return result
