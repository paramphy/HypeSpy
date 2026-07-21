"""
Shared assertion helpers for HyperspectralSpy tests.
"""

from __future__ import annotations

import numpy as np


def assert_new_cube(original, processed):
    """
    Assert that preprocessing returns a new HyperspectralCube instance.
    """

    assert processed is not original


def assert_shape_preserved(original, processed):
    """
    Assert that the cube shape is unchanged.
    """

    assert processed.shape == original.shape


def assert_wavelengths_preserved(original, processed):
    """
    Assert that wavelengths are unchanged.
    """

    np.testing.assert_array_equal(
        processed.wavelengths,
        original.wavelengths,
    )


def assert_metadata_preserved(original, processed):
    """
    Assert that metadata is unchanged.
    """

    assert processed.metadata == original.metadata


def assert_name_preserved(original, processed):
    """
    Assert that the cube name is unchanged.
    """

    assert processed.name == original.name


def assert_original_data_unchanged(original, original_data):
    """
    Assert that the original cube data has not been modified.
    """

    np.testing.assert_array_equal(
        original.data,
        original_data,
    )


def assert_data_changed(original, processed):
    """
    Assert that preprocessing modifies the cube data.
    """

    assert not np.array_equal(
        original.data,
        processed.data,
    )


def assert_dtype_preserved(original, processed):
    """
    Assert that the data type is unchanged.
    """

    assert processed.data.dtype == original.data.dtype


def assert_band_count_preserved(original, processed):
    """
    Assert that the number of spectral bands is unchanged.
    """

    assert processed.data.shape[2] == original.data.shape[2]


def assert_spatial_shape_preserved(original, processed):
    """
    Assert that the spatial dimensions are unchanged.
    """

    assert processed.data.shape[:2] == original.data.shape[:2]


def assert_float_dtype(processed):
    assert np.issubdtype(
        processed.data.dtype,
        np.floating,
    )
