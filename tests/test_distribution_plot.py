import numpy as np

from hyperspectralspy.visualization.distribution import distribution_histogram


def test_distribution_histogram_uses_finite_values():
    centers, density, counts = distribution_histogram([1.0, 1.0, 2.0, np.nan, np.inf])
    assert centers.size == density.size == counts.size
    assert int(counts.sum()) == 3
    assert np.all(density >= 0)


def test_distribution_histogram_empty_values():
    centers, density, counts = distribution_histogram([np.nan, np.inf])
    assert centers.size == density.size == counts.size == 0
