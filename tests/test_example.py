"""Smoke tests for the installed public package interface."""

from pathlib import Path

import numpy as np

import hypespy as hs

from tests.conftest import HDR_FILE, TEST_DATA


def test_package_exposes_version_and_loader():
    assert isinstance(hs.__version__, str)
    assert hs.__version__
    assert callable(hs.load)


def test_load_accepts_header_path():
    cube = hs.load(HDR_FILE)

    assert isinstance(cube, hs.HyperspectralCube)
    assert cube.data.ndim == 3
    assert cube.wavelengths is not None
    assert cube.wavelengths.size == cube.bands


def test_load_accepts_binary_path():
    header = HDR_FILE
    binary = header.with_suffix(".bil")

    from_header = hs.load(header)
    from_binary = hs.load(binary)

    np.testing.assert_array_equal(from_header.data, from_binary.data)
    np.testing.assert_array_equal(from_header.wavelengths, from_binary.wavelengths)


def test_benchmark_files_are_present():
    assert Path(HDR_FILE).is_file()
    assert (TEST_DATA / "cube1.bil").is_file()


def test_legacy_import_alias_remains_available():
    import hyperspectralspy as legacy_hs

    assert legacy_hs.load is hs.load
    assert legacy_hs.HyperspectralCube is hs.HyperspectralCube
