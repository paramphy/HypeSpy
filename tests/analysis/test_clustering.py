"""Tests for hyperspectral cube clustering methods."""

import numpy as np
import pytest


def _sample_mask(shape, n_samples=4000, random_state=42):
    """Create a reproducible spatial mask for algorithms with sample limits."""
    rng = np.random.default_rng(random_state)
    selected = rng.choice(np.prod(shape), size=n_samples, replace=False)
    mask = np.zeros(np.prod(shape), dtype=bool)
    mask[selected] = True
    return mask.reshape(shape)


def evaluate_clustering(cluster_cube, labels, threshold=0.90, mask=None):
    """Compare predicted clusters with ground truth using adjusted Rand index."""
    from sklearn.metrics import adjusted_rand_score

    prediction = cluster_cube.data.squeeze()
    if mask is not None:
        prediction = prediction[mask]
        labels = labels[mask]
    score = adjusted_rand_score(labels.ravel(), prediction.ravel())
    assert score > threshold
    return score


def test_kmeans(benchmark_cube):
    cube, labels, _ = benchmark_cube
    cluster_cube, _ = cube.analysis.kmeans(
        n_clusters=len(np.unique(labels)), random_state=42
    )
    evaluate_clustering(cluster_cube, labels)


def test_agglomerative(benchmark_cube):
    cube, labels, _ = benchmark_cube
    mask = _sample_mask(labels.shape)
    cluster_cube, model = cube.analysis.agglomerative(n_clusters=6, mask=mask)
    evaluate_clustering(cluster_cube, labels, mask=mask)
    assert model.n_clusters == 6


def test_gaussian_mixture(benchmark_cube):
    cube, labels, _ = benchmark_cube
    cluster_cube, model = cube.analysis.gaussian_mixture(
        n_components=len(np.unique(labels)), random_state=42
    )
    evaluate_clustering(cluster_cube, labels, threshold=0.70)
    assert model.n_components == 6


def test_spectral_clustering(benchmark_cube):
    cube, labels, _ = benchmark_cube
    mask = _sample_mask(labels.shape, n_samples=4000)
    cluster_cube, model = cube.analysis.spectral(
        n_clusters=len(np.unique(labels)), random_state=42, mask=mask
    )
    evaluate_clustering(cluster_cube, labels, threshold=0.70, mask=mask)
    assert model.n_clusters == 6


def test_dbscan(benchmark_cube):
    cube, labels, _ = benchmark_cube
    mask = _sample_mask(labels.shape, n_samples=4000)
    cluster_cube, _ = cube.analysis.dbscan(eps=20, min_samples=10, mask=mask)
    prediction = cluster_cube.data.squeeze()[mask]
    unique = np.unique(prediction)
    assert unique.size >= 1
    assert np.all(unique >= -1)
    assert -1 in unique


@pytest.mark.parametrize(
    "method", ["kmeans", "agglomerative", "spectral", "gaussian_mixture"]
)
def test_cluster_cube_metadata(benchmark_cube, method):
    cube, labels, _ = benchmark_cube
    kwargs = {"n_clusters": len(np.unique(labels))}
    if method == "gaussian_mixture":
        kwargs = {"n_components": len(np.unique(labels))}
    if method in {"agglomerative", "spectral"}:
        kwargs["mask"] = _sample_mask(labels.shape, n_samples=4000)

    cluster_cube, _ = getattr(cube.analysis, method)(**kwargs)
    assert cluster_cube.data.shape == (cube.lines, cube.samples, 1)
    assert cluster_cube.bands == 1
    assert cluster_cube.wavelengths.size == 1


@pytest.mark.parametrize("clusters", [0, -1])
def test_invalid_cluster_number(benchmark_cube, clusters):
    cube, _, _ = benchmark_cube
    with pytest.raises(ValueError):
        cube.analysis.kmeans(n_clusters=clusters)
