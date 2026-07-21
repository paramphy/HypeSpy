"""
Unit tests for the CubePlotter class.
"""

from __future__ import annotations

import matplotlib

# Use a non-interactive backend for testing
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy.testing as npt
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def test_plot_object_exists(cube):
    """
    Cube should expose a plot object.
    """
    assert cube.plot is not None


def test_plot_is_singleton(cube):
    """
    Accessing cube.plot repeatedly should return the same object.
    """
    assert cube.plot is cube.plot


def test_band_plot_returns_figure_and_axes(cube):
    """
    Band plot should return Figure and Axes.
    """
    fig, ax = cube.plot.band(0)

    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)

    plt.close(fig)


def test_band_plot_contains_image(cube):
    """
    Band plot should contain exactly one image.
    """
    fig, ax = cube.plot.band(0)

    assert len(ax.images) == 1

    plt.close(fig)


def test_band_invalid_index(cube):
    """
    Invalid band index should raise IndexError.
    """
    with pytest.raises(IndexError):
        cube.plot.band(cube.shape[2])


def test_spectrum_plot_returns_figure_and_axes(cube):
    """
    Spectrum plot should return Figure and Axes.
    """
    fig, ax = cube.plot.spectrum(0, 0)

    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)

    plt.close(fig)


def test_spectrum_plot_contains_line(cube):
    """
    Spectrum plot should contain one line.
    """
    fig, ax = cube.plot.spectrum(0, 0)

    assert len(ax.lines) == 1

    plt.close(fig)


def test_spectrum_invalid_coordinates(cube):
    """
    Invalid spectrum coordinates should raise IndexError.
    """
    with pytest.raises(IndexError):
        cube.plot.spectrum(
            cube.shape[0],
            cube.shape[1],
        )


def test_rgb_plot_returns_figure_and_axes(cube):
    """
    RGB plot should return Figure and Axes.
    """
    fig, ax = cube.plot.rgb()

    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)

    plt.close(fig)


def test_rgb_plot_contains_image(cube):
    """
    RGB plot should contain exactly one image.
    """
    fig, ax = cube.plot.rgb()

    assert len(ax.images) == 1

    plt.close(fig)


def test_rgb_does_not_modify_cube(cube):
    """
    RGB plotting should never modify cube data.
    """
    original = cube.data.copy()

    fig, ax = cube.plot.rgb()

    npt.assert_array_equal(
        cube.data,
        original,
    )

    plt.close(fig)


def test_band_title_exists(cube):
    """
    Band plot should have a title.
    """
    fig, ax = cube.plot.band(0)

    assert ax.get_title() != ""

    plt.close(fig)


def test_spectrum_axis_labels(cube):
    """
    Spectrum plot should label both axes.
    """
    fig, ax = cube.plot.spectrum(0, 0)

    assert ax.get_xlabel() != ""
    assert ax.get_ylabel() != ""

    plt.close(fig)
