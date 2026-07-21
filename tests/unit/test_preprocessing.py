"""
Unit tests for the CubeProcessor class.
"""

from __future__ import annotations

import numpy.testing as npt
import pytest


def test_preprocess_object_exists(cube):
    """
    Cube should expose a preprocessing object.
    """
    assert cube.preprocess is not None


def test_preprocess_is_singleton(cube):
    """
    Accessing cube.preprocess repeatedly should return the same object.
    """
    assert cube.preprocess is cube.preprocess


def test_normalize_returns_new_cube(cube):
    """
    Normalization should return a new cube.
    """
    normalized = cube.preprocess.normalize()

    assert normalized is not cube


def test_normalize_preserves_shape(cube):
    """
    Normalization should not change cube dimensions.
    """
    normalized = cube.preprocess.normalize()

    assert normalized.shape == cube.shape


def test_normalize_preserves_wavelengths(cube):
    """
    Wavelengths should not change after normalization.
    """
    normalized = cube.preprocess.normalize()

    if cube.wavelengths is not None:
        npt.assert_array_equal(
            cube.wavelengths,
            normalized.wavelengths,
        )


def test_normalize_preserves_metadata(cube):
    """
    Metadata should be preserved.
    """
    normalized = cube.preprocess.normalize()

    assert cube.metadata == normalized.metadata


def test_normalize_range(cube):
    """
    Min-max normalization should produce values in [0, 1].
    """
    normalized = cube.preprocess.normalize()

    assert normalized.analysis.min() == pytest.approx(0.0)
    assert normalized.analysis.max() == pytest.approx(1.0)


def test_normalize_does_not_modify_original(cube):
    """
    Original cube must remain unchanged.
    """
    original = cube.data.copy()

    cube.preprocess.normalize()

    npt.assert_array_equal(
        original,
        cube.data,
    )


@pytest.mark.parametrize(
    "crop_kwargs",
    [
        dict(lines=(0, 100)),
        dict(samples=(0, 100)),
        dict(bands=(0, 50)),
        dict(
            lines=(0, 100),
            samples=(0, 100),
        ),
        dict(
            lines=(0, 100),
            samples=(0, 100),
            bands=(0, 50),
        ),
    ],
)
def test_crop_returns_new_cube(cube, crop_kwargs):
    """
    Cropping should always return a new cube.
    """
    cropped = cube.preprocess.crop(**crop_kwargs)

    assert cropped is not cube


def test_crop_reduces_shape(cube):
    """
    Crop dimensions should be correct.
    """
    cropped = cube.preprocess.crop(
        lines=(0, 100),
        samples=(0, 200),
        bands=(0, 50),
    )

    assert cropped.shape == (100, 200, 50)


def test_crop_preserves_original(cube):
    """
    Cropping must not modify the original cube.
    """
    original = cube.data.copy()

    cube.preprocess.crop(
        lines=(0, 100),
    )

    npt.assert_array_equal(
        original,
        cube.data,
    )


# def test_clip_returns_new_cube(cube):
#    """
#    Clip should return a new cube.
#    """
#    clipped = cube.preprocess.clip(
#        min=100,
#        max=500,
#    )
#
#    assert clipped is not cube
#
#
# def test_clip_limits_values(cube):
#    """
#    All values should lie inside the clipping range.
#    """
#    clipped = cube.preprocess.clip(
#        min=100,
#        max=500,
#    )
#
#    assert clipped.analysis.min() >= 100
#    assert clipped.analysis.max() <= 500
#
#
# def test_clip_preserves_shape(cube):
#    """
#    Clipping should not change cube dimensions.
#    """
#    clipped = cube.preprocess.clip(
#        min=100,
#        max=500,
#    )
#
#    assert clipped.shape == cube.shape
