"""
Unit tests for the HyperspectralCube class.
"""

from __future__ import annotations

import numpy as np
import pytest


def test_cube_shape(cube):
    """
    Test that the cube reports the correct shape.
    """
    assert cube.shape == cube.data.shape


def test_cube_dimensions(cube):
    """
    Test that cube dimensions are positive.
    """
    lines, samples, bands = cube.shape

    assert lines > 0
    assert samples > 0
    assert bands > 0


def test_wavelength_count(cube):
    """
    Number of wavelengths should equal the number of bands.
    """
    if cube.wavelengths is None:
        return

    assert len(cube.wavelengths) == cube.shape[2]


def test_band_extraction(cube):
    """
    Test extracting a single band.
    """
    band = cube.band(0)

    assert band.shape == (
        cube.shape[0],
        cube.shape[1],
    )


def test_spectrum_extraction(cube):
    """
    Test extracting a spectrum.
    """
    spectrum = cube.spectrum(0, 0)

    assert spectrum.shape == (cube.shape[2],)


def test_copy_returns_new_object(cube):
    """
    copy() should return a new object.
    """
    cube2 = cube.copy()

    assert cube is not cube2


def test_copy_independent_data(cube):
    cube2 = cube.copy()

    assert cube is not cube2
    assert cube.data is not cube2.data


def test_copy_preserves_data(cube):
    """
    Data should initially be identical.
    """
    cube2 = cube.copy()

    assert np.array_equal(
        cube.data,
        cube2.data,
    )


def test_copy_preserves_wavelengths(cube):
    """
    Wavelength vector should be preserved.
    """
    if cube.wavelengths is None:
        return

    cube2 = cube.copy()

    assert np.array_equal(
        cube.wavelengths,
        cube2.wavelengths,
    )


def test_cube_name(cube):
    """
    Cube should have a name.
    """
    assert isinstance(cube.name, str)


def test_cube_dtype(cube):
    """
    Cube dtype should match the underlying NumPy array.
    """
    assert cube.dtype == cube.data.dtype


def test_metadata_is_dictionary(cube):
    """
    Metadata should always be a dictionary.
    """
    assert isinstance(cube.metadata, dict)


def test_repr(cube):
    """
    __repr__ should return a string containing useful information.
    """
    representation = repr(cube)

    assert isinstance(representation, str)

    assert "HyperspectralCube" in representation


def test_invalid_band_index(cube):
    """
    Requesting a non-existent band should raise IndexError.
    """
    with pytest.raises(IndexError):
        cube.band(cube.shape[2])


# def test_negative_band_index(cube):
#    """
#    Negative band indices are not allowed.
#    """
#    with pytest.raises(IndexError):
#        cube.band(-1)


def test_invalid_spectrum_position(cube):
    """
    Requesting a spectrum outside the image should fail.
    """
    with pytest.raises(IndexError):
        cube.spectrum(
            cube.shape[0],
            cube.shape[1],
        )


def test_copy_metadata(cube):
    """
    Metadata should be preserved.
    """
    cube2 = cube.copy()

    assert cube.metadata == cube2.metadata


def test_copy_name(cube):
    """
    Cube name should be preserved.
    """
    cube2 = cube.copy()

    assert cube.name == cube2.name
