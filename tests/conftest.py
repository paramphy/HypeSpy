"""
Shared pytest fixtures for HyperspectralSpy.
"""

from pathlib import Path

import numpy as np
import pytest

import hyperspectralspy as hs

TEST_DATA = Path(__file__).parent / "data"

HDR_FILE = TEST_DATA / "cube1.hdr"
LABEL_FILE = TEST_DATA / "cube1_labels.npy"
MATERIAL_FILE = TEST_DATA / "cube1_materials.npy"


@pytest.fixture(scope="session")
def cube():
    """
    Load the benchmark hyperspectral cube.
    """
    return hs.load(HDR_FILE)


@pytest.fixture(scope="session")
def labels():
    """
    Ground-truth material labels.
    """
    return np.load(LABEL_FILE)


@pytest.fixture(scope="session")
def materials():
    """
    Ground-truth material spectra.
    """
    return np.load(MATERIAL_FILE)


@pytest.fixture(scope="session")
def benchmark_cube(cube, labels, materials):
    """
    Complete benchmark dataset.
    """
    return cube, labels, materials

@pytest.fixture(scope="session")
def cube():
    """
    Load the benchmark hyperspectral cube.
    """
    return hs.load(HDR_FILE)

@pytest.fixture
def cube_copy(cube):
    """
    Return a writable copy of the benchmark cube for tests
    that modify data.
    """
    return cube.copy()