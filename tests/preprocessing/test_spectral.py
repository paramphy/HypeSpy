"""
Tests for spectral preprocessing.
"""

import numpy as np
import pytest

from tests.helpers import (
    assert_band_count_preserved,
    assert_data_changed,
    assert_dtype_preserved,
    assert_metadata_preserved,
    assert_name_preserved,
    assert_new_cube,
    assert_original_data_unchanged,
    assert_shape_preserved,
    assert_spatial_shape_preserved,
    assert_wavelengths_preserved,
)


class TestSavitzkyGolay:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2 = cube.preprocess.smooth(method="savitzky_golay")

        assert_new_cube(cube, cube2)
        assert_shape_preserved(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)
        assert_band_count_preserved(cube, cube2)
        assert np.issubdtype(cube2.data.dtype, np.floating)
        assert_wavelengths_preserved(cube, cube2)
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)
        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

    @pytest.mark.parametrize("window_length", [0, -1, 2, 100])
    def test_invalid_window_length(
        self,
        cube,
        window_length,
    ):

        with pytest.raises(ValueError):
            cube.preprocess.smooth(
                method="savitzky_golay",
                window_length=window_length,
            )

    def test_invalid_polyorder(self, cube):

        with pytest.raises(ValueError):
            cube.preprocess.smooth(
                method="savitzky_golay",
                window_length=5,
                polyorder=5,
            )


class TestGaussian:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2 = cube.preprocess.smooth(
            method="gaussian",
            sigma=2,
        )

        assert_new_cube(cube, cube2)
        assert_shape_preserved(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)
        assert_band_count_preserved(cube, cube2)
        assert_dtype_preserved(cube, cube2)
        assert_wavelengths_preserved(cube, cube2)
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)
        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

    @pytest.mark.parametrize("sigma", [0, -1, -5])
    def test_invalid_sigma(
        self,
        cube,
        sigma,
    ):

        with pytest.raises(ValueError):
            cube.preprocess.smooth(
                method="gaussian",
                sigma=sigma,
            )


class TestMedian:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2 = cube.preprocess.smooth(
            method="median",
            size=3,
        )

        assert_new_cube(cube, cube2)
        assert_shape_preserved(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)
        assert_band_count_preserved(cube, cube2)
        assert_dtype_preserved(cube, cube2)
        assert_wavelengths_preserved(cube, cube2)
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)
        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

    @pytest.mark.parametrize("size", [0, -1, 2, 100])
    def test_invalid_size(
        self,
        cube,
        size,
    ):

        with pytest.raises(ValueError):
            cube.preprocess.smooth(
                method="median",
                size=size,
            )


class TestMovingAverage:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2 = cube.preprocess.smooth(
            method="moving_average",
            size=5,
        )

        assert_new_cube(cube, cube2)
        assert_shape_preserved(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)
        assert_band_count_preserved(cube, cube2)
        assert_dtype_preserved(cube, cube2)
        assert_wavelengths_preserved(cube, cube2)
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)
        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

    @pytest.mark.parametrize("size", [0, -1, 2, 100])
    def test_invalid_size(
        self,
        cube,
        size,
    ):

        with pytest.raises(ValueError):
            cube.preprocess.smooth(
                method="moving_average",
                size=size,
            )


class TestDispatcher:

    def test_unknown_method(self, cube):

        with pytest.raises(ValueError):
            cube.preprocess.smooth(
                method="banana",
            )

    @pytest.mark.parametrize(
        "method",
        [
            "GAUSSIAN",
            "Gaussian",
            "gAuSsIaN",
        ],
    )
    def test_case_insensitive(
        self,
        cube,
        method,
    ):

        cube2 = cube.preprocess.smooth(
            method=method,
            sigma=1,
        )

        assert cube2 is not None
