"""
A user should be able to load a cube, preprocess it,
analyse it and visualize it.
"""

import matplotlib.pyplot as plt
import numpy.testing as npt


def test_complete_workflow(cube):

    cube = cube.preprocess.normalize()

    mean = cube.analysis.mean()

    fig, ax = cube.plot.band(20)

    assert mean >= 0

    assert fig is not None
    assert ax is not None

    plt.close(fig)


def test_analysis_after_normalization(cube):

    cube = cube.preprocess.normalize()

    mean = cube.analysis.mean()

    std = cube.analysis.std()

    assert 0 <= mean <= 1
    assert std >= 0


def test_crop_then_analysis(cube):

    cropped = cube.preprocess.crop(
        lines=(0, 100),
        samples=(0, 100),
    )

    mean = cropped.analysis.mean()

    assert mean >= 0

    assert cropped.shape == (
        100,
        100,
        cube.shape[2],
    )


def test_crop_then_plot(cube):

    cropped = cube.preprocess.crop(
        lines=(0, 100),
        samples=(0, 100),
    )

    fig, ax = cropped.plot.band(10)

    assert fig is not None

    plt.close(fig)


def test_copy_independent_workflow(cube):

    cube2 = cube.copy()

    cube2 = cube2.preprocess.normalize()

    assert cube is not cube2

    npt.assert_array_equal(
        cube.wavelengths,
        cube2.wavelengths,
    )


def test_full_processing_pipeline(cube):

    result = cube.preprocess.normalize().preprocess.crop(
        lines=(100, 300),
        samples=(100, 300),
    )

    mean = result.analysis.mean()

    assert result.shape == (
        200,
        200,
        cube.shape[2],
    )

    assert mean >= 0
