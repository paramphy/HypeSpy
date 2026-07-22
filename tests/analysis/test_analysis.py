"""
Tests for analysis module.
"""

import numpy as np
import pytest
from sklearn.decomposition import (
    NMF,
    PCA,
    FastICA,
    TruncatedSVD,
)

from tests.helpers import (
    assert_data_changed,
    assert_metadata_preserved,
    assert_name_preserved,
    assert_new_cube,
    assert_original_data_unchanged,
    assert_spatial_shape_preserved,
)


class TestPCA:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2, model = cube.analysis.pca(
            n_components=3,
        )

        assert_new_cube(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)

        assert cube2.shape[2] == 3

        assert np.issubdtype(
            cube2.data.dtype,
            np.floating,
        )
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)

        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

        assert cube2.spectral_axis_name == "Principal Component"

        assert isinstance(model, PCA)

    @pytest.mark.parametrize("n_components", [0, -1, 100])
    def test_invalid_n_components(
        self,
        cube,
        n_components,
    ):

        with pytest.raises(ValueError):
            cube.analysis.pca(
                n_components=n_components,
            )


class TestNMF:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2, model = cube.analysis.nmf(
            n_components=3,
        )

        assert_new_cube(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)

        assert cube2.shape[2] == 3

        assert np.issubdtype(
            cube2.data.dtype,
            np.floating,
        )
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)

        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

        assert cube2.spectral_axis_name == "NMF Component"

        assert isinstance(model, NMF)

    @pytest.mark.parametrize("n_components", [0, -1, 100])
    def test_invalid_n_components(
        self,
        cube,
        n_components,
    ):

        with pytest.raises(ValueError):
            cube.analysis.nmf(
                n_components=n_components,
            )

    # def test_negative_data(self, cube):


#
#    cube.data = cube.data.astype(float)
#
#    cube.data -= cube.data.max() * 2
#
#    with pytest.raises(ValueError):
#        cube.analysis.nmf()


class TestICA:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2, model = cube.analysis.ica(
            n_components=3,
        )

        assert_new_cube(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)

        assert cube2.shape[2] == 3

        assert np.issubdtype(
            cube2.data.dtype,
            np.floating,
        )
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)

        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

        assert cube2.spectral_axis_name == "Independent Component"

        assert isinstance(model, FastICA)

    @pytest.mark.parametrize("n_components", [0, -1, 100])
    def test_invalid_n_components(
        self,
        cube,
        n_components,
    ):

        with pytest.raises(ValueError):
            cube.analysis.ica(
                n_components=n_components,
            )


class TestTruncatedSVD:

    def test_returns_new_cube(self, cube):

        original = cube.data.copy()

        cube2, model = cube.analysis.truncated_svd(
            n_components=3,
        )

        assert_new_cube(cube, cube2)
        assert_spatial_shape_preserved(cube, cube2)

        assert cube2.shape[2] == 3

        assert np.issubdtype(
            cube2.data.dtype,
            np.floating,
        )
        assert_metadata_preserved(cube, cube2)
        assert_name_preserved(cube, cube2)

        assert_original_data_unchanged(cube, original)
        assert_data_changed(cube, cube2)

        assert cube2.spectral_axis_name == "SVD Component"

        assert isinstance(model, TruncatedSVD)

    @pytest.mark.parametrize("n_components", [0, -1, 100])
    def test_invalid_n_components(
        self,
        cube,
        n_components,
    ):

        with pytest.raises(ValueError):
            cube.analysis.truncated_svd(
                n_components=n_components,
            )
