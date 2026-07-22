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


# class TestDerivate:
#
#    def test_returns_new_cube(self, cube):
#
#        original = cube.data.copy()
#
#        cube2 = cube.preprocess.derivate(
#            method="savitzky_golay",
#        )
#
#        assert_new_cube(cube, cube2)
#        assert_shape_preserved(cube, cube2)
#        assert_spatial_shape_preserved(cube, cube2)
#        assert_band_count_preserved(cube, cube2)
#        assert_dtype_preserved(cube, cube2)
#        assert_wavelengths_preserved(cube, cube2)
#        assert_metadata_preserved(cube, cube2)
#        assert_name_preserved(cube, cube2)
#        assert_original_data_unchanged(cube, original)
#        assert_data_changed(cube, cube2)
#
#    @pytest.mark.parametrize("order", [0, -1, 3])
#    def test_invalid_order(self, cube, order):
#
#        with pytest.raises(ValueError):
#            cube.preprocess.derivate(
#                method="savitzky_golay",
#                order=order,
#            )
#
# class TestNormalization:
#
#    @pytest.mark.parametrize(
#        "method",
#        [
#            "minmax",
#            "max",
#            "vector",
#            "area",
#        ],
#    )
#    def test_returns_new_cube(
#        self,
#        cube,
#        method,
#    ):
#
#        original = cube.data.copy()
#
#        cube2 = cube.preprocess.normalize(
#            method=method,
#        )
#
#        assert_new_cube(cube, cube2)
#        assert_shape_preserved(cube, cube2)
#        assert_spatial_shape_preserved(cube, cube2)
#        assert_band_count_preserved(cube, cube2)
#        assert_dtype_preserved(cube, cube2)
#        assert_wavelengths_preserved(cube, cube2)
#        assert_metadata_preserved(cube, cube2)
#        assert_name_preserved(cube, cube2)
#        assert_original_data_unchanged(cube, original)
#
# class TestSNV:
#
#    def test_returns_new_cube(self, cube):
#
#        original = cube.data.copy()
#
#        cube2 = cube.preprocess.snv()
#
#        assert_new_cube(cube, cube2)
#        assert_shape_preserved(cube, cube2)
#        assert_spatial_shape_preserved(cube, cube2)
#        assert_band_count_preserved(cube, cube2)
#        assert_dtype_preserved(cube, cube2)
#        assert_wavelengths_preserved(cube, cube2)
#        assert_metadata_preserved(cube, cube2)
#        assert_name_preserved(cube, cube2)
#        assert_original_data_unchanged(cube, original)
#        assert_data_changed(cube, cube2)
#
# class TestMSC:
#
#    def test_returns_new_cube(self, cube):
#
#        original = cube.data.copy()
#
#        cube2 = cube.preprocess.msc()
#
#        assert_new_cube(cube, cube2)
#        assert_shape_preserved(cube, cube2)
#        assert_spatial_shape_preserved(cube, cube2)
#        assert_band_count_preserved(cube, cube2)
#        assert_dtype_preserved(cube, cube2)
#        assert_wavelengths_preserved(cube, cube2)
#        assert_metadata_preserved(cube, cube2)
#        assert_name_preserved(cube, cube2)
#        assert_original_data_unchanged(cube, original)
#        assert_data_changed(cube, cube2)
#
# class TestResample:
#
#    def test_resample(self, cube):
#
#        wavelengths = np.linspace(
#            cube.wavelengths.min(),
#            cube.wavelengths.max(),
#            50,
#        )
#
#        cube2 = cube.preprocess.resample(
#            wavelengths=wavelengths,
#        )
#
#        assert cube2.shape[0] == cube.shape[0]
#        assert cube2.shape[1] == cube.shape[1]
#        assert cube2.shape[2] == 50
#
#        assert np.array_equal(
#            cube2.wavelengths,
#            wavelengths,
#        )
#
# class TestCropBands:
#
#    def test_crop_bands(self, cube):
#
#        start = cube.wavelengths[20]
#        stop = cube.wavelengths[60]
#
#        cube2 = cube.preprocess.crop_bands(
#            start=start,
#            stop=stop,
#        )
#
#        assert cube2.shape[2] < cube.shape[2]
#
#        assert cube2.wavelengths.min() >= start
#        assert cube2.wavelengths.max() <= stop
#
# class TestNormalizeDispatcher:
#
#    def test_unknown_method(self, cube):
#
#        with pytest.raises(ValueError):
#            cube.preprocess.normalize(
#                method="banana",
#            )
#
#    @pytest.mark.parametrize(
#        "method",
#        [
#            "MINMAX",
#            "MinMax",
#            "mInMaX",
#        ],
#    )
#    def test_case_insensitive(
#        self,
#        cube,
#        method,
#    ):
#
#        cube2 = cube.preprocess.normalize(
#            method=method,
#        )
#
#        assert cube2 is not None
#
# class TestDerivateDispatcher:
#
#    def test_unknown_method(self, cube):
#
#        with pytest.raises(ValueError):
#            cube.preprocess.derivate(
#                method="banana",
#            )
