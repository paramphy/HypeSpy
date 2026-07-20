"""
Spatial cropping routines for HyperspectralSpy.

This module provides cropping operations for HyperspectralCube objects.
"""

from __future__ import annotations

from typing import Optional, Tuple


def crop(
    cube,
    *,
    lines: Optional[Tuple[int, int]] = None,
    samples: Optional[Tuple[int, int]] = None,
    bands: Optional[Tuple[int, int]] = None,
):
    """
    Crop a hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    lines : tuple(int, int), optional
        Line (row) range as (start, stop).

    samples : tuple(int, int), optional
        Sample (column) range as (start, stop).

    bands : tuple(int, int), optional
        Spectral band range as (start, stop).

    Returns
    -------
    HyperspectralCube
        Cropped copy of the cube.

    Examples
    --------
    Crop spatial dimensions only

    >>> cube2 = cube.preprocess.crop(
    ...     lines=(100, 500),
    ...     samples=(200, 600)
    ... )

    Crop only spectral bands

    >>> cube2 = cube.preprocess.crop(
    ...     bands=(50, 150)
    ... )

    Crop all dimensions

    >>> cube2 = cube.preprocess.crop(
    ...     lines=(100, 500),
    ...     samples=(200, 600),
    ...     bands=(20, 120)
    ... )
    """

    n_lines, n_samples, n_bands = cube.data.shape

    line_slice = _validate_range(lines, n_lines, "lines")
    sample_slice = _validate_range(samples, n_samples, "samples")
    band_slice = _validate_range(bands, n_bands, "bands")

    new_cube = cube.copy()

    new_cube._data = cube.data[
        line_slice,
        sample_slice,
        band_slice,
    ].copy()

    # Crop wavelength vector if available
    if cube.wavelengths is not None:
        new_cube._wavelengths = cube.wavelengths[band_slice].copy()

    return new_cube


def _validate_range(rng, size, name):
    """
    Validate a crop range and return a slice.
    """

    if rng is None:
        return slice(None)

    if len(rng) != 2:
        raise ValueError(
            f"{name} must be a tuple of (start, stop)."
        )

    start, stop = rng

    if start is None:
        start = 0

    if stop is None:
        stop = size

    if start < 0:
        raise ValueError(
            f"{name}: start must be >= 0."
        )

    if stop > size:
        raise ValueError(
            f"{name}: stop exceeds dimension size ({size})."
        )

    if start >= stop:
        raise ValueError(
            f"{name}: start must be smaller than stop."
        )

    return slice(start, stop)