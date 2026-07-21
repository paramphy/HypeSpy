"""
Statistical analysis functions for HyperspectralCube.
"""

from __future__ import annotations

import numpy as np


def cube_mean(cube):
    """
    Return the mean intensity of the hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube

    Returns
    -------
    float
    """
    return float(np.mean(cube.data))


def cube_std(cube):
    """
    Return the standard deviation of the hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube

    Returns
    -------
    float
    """
    return float(np.std(cube.data))


def cube_min(cube):
    """
    Return the minimum intensity of the hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube

    Returns
    -------
    float
    """
    return float(np.min(cube.data))


def cube_max(cube):
    """
    Return the maximum intensity of the hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube

    Returns
    -------
    float
    """
    return float(np.max(cube.data))


def cube_median(cube):
    """
    Return the median intensity of the hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube

    Returns
    -------
    float
    """
    return float(np.median(cube.data))


def cube_percentile(cube, q):
    """
    Return the q-th percentile intensity.

    Parameters
    ----------
    cube : HyperspectralCube

    q : float
        Percentile between 0 and 100.

    Returns
    -------
    float
    """
    return float(np.percentile(cube.data, q))
