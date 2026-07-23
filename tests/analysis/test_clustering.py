import numpy as np
import pytest

import hyperspectralspy as hs

from pathlib import Path
from sklearn.metrics import adjusted_rand_score

from tests.conftest import labels

DATA_DIR = Path(__file__).parent.parent / "data"

HDR_FILE = DATA_DIR / "cube1.hdr"
LABEL_FILE = DATA_DIR / "cube1_labels.npy"

@pytest.fixture(scope="module")
def benchmark_cube():

    cube = hs.load(HDR_FILE)

    labels = np.load(LABEL_FILE)

    return cube, labels

def evaluate_clustering(cluster_cube, labels, threshold=0.90):
    """
    Compare predicted clusters with ground truth.

    Returns
    -------
    float
        Adjusted Rand Index.
    """

    prediction = cluster_cube.data.squeeze()

    score = adjusted_rand_score(
        labels.ravel(),
        prediction.ravel(),
    )

    assert score > threshold

    return score

def test_kmeans(benchmark_cube):

    cube, labels, _ = benchmark_cube

    cluster_cube, model = cube.analysis.kmeans(
        n_clusters=len(np.unique(labels)),
        random_state=42,
    )

    score = evaluate_clustering(cluster_cube, labels)

    assert score > 0.95

def test_agglomerative(benchmark_cube):

    cube, labels = benchmark_cube
    cluster_cube, model = cube.analysis.agglomerative(
        n_clusters=6,
    )

    score = evaluate_clustering(
        cluster_cube,
        labels,
    )

    assert model.n_clusters == 6

def test_gaussian_mixture(benchmark_cube):

    cube, labels = benchmark_cube

    cluster_cube, model = cube.analysis.gaussian_mixture(
        n_components=len(np.unique(labels)),
        random_state=42,
    )

    score = evaluate_clustering(
        cluster_cube,
        labels,
    )

    assert model.n_components == 6

def test_spectral_clustering(benchmark_cube):

    cube, labels = benchmark_cube

    cluster_cube, model = cube.analysis.spectral_clustering(
        n_clusters=len(np.unique(labels)),
        random_state=42,
    )

    score = evaluate_clustering(
        cluster_cube,
        labels,
        threshold=0.88,
    )

    assert model.n_clusters == 6

def test_dbscan(benchmark_cube):

    cube, labels = benchmark_cube

    cluster_cube, model = cube.analysis.dbscan(
        eps=20,
        min_samples=10,
    )

    prediction = cluster_cube.data.squeeze()

    unique = np.unique(prediction)

    assert len(unique) >= len(np.unique(labels))
    assert -1 in unique

@pytest.mark.parametrize(
    "method",
    [
        "kmeans",
        "agglomerative",
        "spectral_clustering",
        "gaussian_mixture",
    ],
)

def test_cluster_cube_metadata(
    benchmark_cube,
    method,
):

    cube, _ = benchmark_cube

    kwargs = {
        "n_clusters": len(np.unique(labels)),
    }

    if method == "gaussian_mixture":
        kwargs = {"n_components": len(np.unique(labels))}

    cluster_cube, _ = getattr(
        cube.analysis,
        method,
    )(**kwargs)

    assert cluster_cube.data.shape == (
        cube.lines,
        cube.samples,
        1,
    )

    assert cluster_cube.bands == 1

    assert cluster_cube.wavelengths.size == 1

@pytest.mark.parametrize(
    "clusters",
    [0, -1],
)
def test_invalid_cluster_number(
    benchmark_cube,
    clusters,
):

    cube, _ = benchmark_cube

    with pytest.raises(ValueError):
        cube.analysis.kmeans(
            n_clusters=clusters,
        )