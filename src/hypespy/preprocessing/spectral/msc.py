"""
Multiplicative Scatter Correction (MSC).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core.cube import HyperspectralCube


def msc(
    cube: HyperspectralCube,
    reference: np.ndarray | None = None,
) -> HyperspectralCube:
    """
    Apply Multiplicative Scatter Correction (MSC).

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    reference : ndarray, optional
        Reference spectrum.
        If None, the mean spectrum of the cube is used.

    Returns
    -------
    HyperspectralCube
        MSC corrected cube.
    """

    data = cube.data.astype(np.float64)

    bands = data.shape[2]

    # ---------------------------------------
    # Reference spectrum
    # ---------------------------------------

    if reference is None:
        reference = np.mean(
            data,
            axis=(0, 1),
        )

    reference = np.asarray(reference, dtype=np.float64)

    if reference.shape != (bands,):
        raise ValueError("reference must have shape (bands,)")

    corrected = np.empty_like(data)

    # ---------------------------------------
    # Correct every spectrum
    # ---------------------------------------

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):

            spectrum = data[i, j]

            slope, intercept = np.polyfit(
                reference,
                spectrum,
                deg=1,
            )

            corrected[i, j] = (spectrum - intercept) / slope

    return cube._new_from_data(corrected)
