"""
Shared pytest fixtures for HyperspectralSpy.
"""

from pathlib import Path

import pytest

import hyperspectralspy as hs

TEST_DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def cube():
    """
    Load the example hyperspectral cube.

    The cube is loaded once per test session and reused by all tests.
    """

    hdr = TEST_DATA / "cube1.hdr"

    return hs.load(hdr)
