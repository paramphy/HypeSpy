"""
Unit tests for the CubeAnalyzer class.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest


@pytest.mark.parametrize(
    ("method_name", "numpy_function"),
    [
        ("mean", np.mean),
        ("std", np.std),
        ("min", np.min),
        ("max", np.max),
        ("median", np.median),
    ],
)
def test_statistics_methods(cube, method_name, numpy_function):
    """
    Compare analysis statistics against NumPy.
    """
    expected = float(numpy_function(cube.data))
    result = getattr(cube.analysis, method_name)()

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "percentile",
    [0, 5, 25, 50, 75, 95, 100],
)
def test_percentile(cube, percentile):
    """
    Percentile calculation should match NumPy.
    """
    expected = float(np.percentile(cube.data, percentile))
    result = cube.analysis.percentile(percentile)

    assert result == pytest.approx(expected)


def test_mean_returns_float(cube):
    """
    Mean should return a Python float.
    """
    assert isinstance(cube.analysis.mean(), float)


def test_std_returns_float(cube):
    """
    Standard deviation should return a Python float.
    """
    assert isinstance(cube.analysis.std(), float)


def test_min_returns_float(cube):
    """
    Minimum should return a Python float.
    """
    assert isinstance(cube.analysis.min(), float)


def test_max_returns_float(cube):
    """
    Maximum should return a Python float.
    """
    assert isinstance(cube.analysis.max(), float)


def test_median_returns_float(cube):
    """
    Median should return a Python float.
    """
    assert isinstance(cube.analysis.median(), float)


def test_analysis_object_exists(cube):
    """
    Cube should expose an analysis object.
    """
    assert cube.analysis is not None


def test_analysis_is_singleton(cube):
    """
    Accessing cube.analysis repeatedly should return the same object.
    """
    assert cube.analysis is cube.analysis


def test_statistics_do_not_modify_data(cube):
    """
    Statistics should never modify cube data.
    """
    original = cube.data.copy()

    cube.analysis.mean()
    cube.analysis.std()
    cube.analysis.min()
    cube.analysis.max()
    cube.analysis.median()

    npt.assert_array_equal(original, cube.data)
