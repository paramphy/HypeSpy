"""Intensity scaling for calibrated hyperspectral cubes."""

from __future__ import annotations

import numpy as np


def scale(cube, factor: float):
    """Return a cube with all intensity values divided by a positive factor."""
    factor = float(factor)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be finite and positive.")
    return cube._new_from_data(np.asarray(cube.data, dtype=np.float32) / factor)
