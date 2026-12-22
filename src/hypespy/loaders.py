from pathlib import Path

from .core import HyperspectralCube
from .io.registry import registry


def load(filename: str | Path) -> HyperspectralCube:
    """
    Load a hyperspectral dataset.

    Parameters
    ----------
    filename
        Path to the dataset.

    Returns
    -------
    HyperspectralCube
        Loaded hyperspectral cube.
    """
    reader = registry.get_reader(filename)

    return reader(filename).read()
