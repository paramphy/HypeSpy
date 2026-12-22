
"""
Clustering algorithms for HyperspectralSpy.

Input:
    HyperspectralCube with data shape (lines, samples, bands).

Output:
    Cluster-label HyperspectralCube with shape (lines, samples, 1).

Label convention:
    -1 = invalid, masked, noise, or unassigned pixel.
     0...N = cluster labels.

Algorithms:
    - K-Means
    - MiniBatch K-Means
    - DBSCAN
    - Agglomerative clustering
    - Spectral clustering
    - Gaussian Mixture Models
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hyperspectralspy.core import HyperspectralCube


# ============================================================
# INTERNAL HELPERS
# ============================================================

def _prepare_spectra(cube, mask=None):
    """
    Convert a hyperspectral cube into a valid pixel-by-band matrix.

    Parameters
    ----------
    cube : HyperspectralCube
    mask : ndarray of bool, optional
        Spatial mask with shape (lines, samples).
        True means the pixel is included.

    Returns
    -------
    X : ndarray
        Valid spectra, shape (n_valid_pixels, bands).
    valid_mask : ndarray
        Spatial mask of pixels retained for clustering.
    """

    data = np.asarray(cube.data)

    if data.ndim != 3:
        raise ValueError(
            "Cube data must have shape (lines, samples, bands)."
        )

    lines, samples, bands = data.shape

    if mask is None:
        spatial_mask = np.ones(
            (lines, samples),
            dtype=bool,
        )
    else:
        spatial_mask = np.asarray(mask, dtype=bool)

        if spatial_mask.shape != (lines, samples):
            raise ValueError(
                "Mask shape must match cube spatial dimensions."
            )

    finite_mask = np.all(
        np.isfinite(data),
        axis=2,
    )

    valid_mask = spatial_mask & finite_mask

    if not np.any(valid_mask):
        raise ValueError(
            "No valid pixels available for clustering."
        )

    X = np.asarray(
        data[valid_mask],
        dtype=np.float32,
    )

    if X.shape[0] < 2:
        raise ValueError(
            "At least two valid pixels are required."
        )

    return X, valid_mask


def _labels_to_cube(cube, labels, valid_mask):
    """
    Restore one-dimensional cluster labels to image coordinates.
    """

    spatial_labels = np.full(
        (cube.lines, cube.samples),
        -1,
        dtype=np.int32,
    )

    labels = np.asarray(labels)

    if labels.size != np.count_nonzero(valid_mask):
        raise ValueError(
            "Number of labels does not match valid pixel count."
        )

    spatial_labels[valid_mask] = labels.astype(np.int32)

    return cube._new_from_data(
        data=spatial_labels[:, :, np.newaxis],
        wavelengths=np.array([0]),
        spectral_axis_name="Cluster",
    )


def _sample_indices(
    n_samples,
    max_samples,
    random_state=None,
):
    """Select reproducible random sample indices."""

    if max_samples is None or n_samples <= max_samples:
        return np.arange(n_samples)

    if max_samples < 2:
        raise ValueError(
            "max_samples must be at least 2."
        )

    rng = np.random.default_rng(random_state)

    return np.sort(
        rng.choice(
            n_samples,
            size=max_samples,
            replace=False,
        )
    )


def _check_sample_limit(
    n_samples,
    max_samples,
    algorithm,
):
    """Prevent unexpectedly expensive clustering operations."""

    if max_samples is not None and n_samples > max_samples:
        raise ValueError(
            f"{algorithm} received {n_samples:,} valid pixels, "
            f"exceeding max_samples={max_samples:,}. "
            "Use a smaller mask or reduce the number of pixels."
        )


# ============================================================
# K-MEANS
# ============================================================

def kmeans(
    cube: HyperspectralCube,
    n_clusters: int = 8,
    *,
    mask=None,
    max_fit_pixels: int | None = None,
    random_state: int | None = 42,
    n_init: int = 10,
):
    """
    Perform K-Means clustering.

    If max_fit_pixels is specified, the model is fitted on a
    random subset and predicts labels for all valid pixels.

    Returns
    -------
    cluster_cube, model
    """

    from sklearn.cluster import KMeans

    if n_clusters < 2:
        raise ValueError(
            "n_clusters must be at least 2."
        )

    X, valid_mask = _prepare_spectra(cube, mask)

    if n_clusters > len(X):
        raise ValueError(
            "n_clusters exceeds the number of valid pixels."
        )

    indices = _sample_indices(
        len(X),
        max_fit_pixels,
        random_state,
    )

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
    )

    model.fit(X[indices])

    labels = model.predict(X)

    cluster_cube = _labels_to_cube(
        cube,
        labels,
        valid_mask,
    )

    return cluster_cube, model


# ============================================================
# MINI-BATCH K-MEANS
# ============================================================

def minibatch_kmeans(
    cube: HyperspectralCube,
    n_clusters: int = 8,
    *,
    mask=None,
    batch_size: int = 4096,
    random_state: int | None = 42,
    n_init: int = 3,
):
    """
    Perform MiniBatch K-Means clustering.

    Recommended for large hyperspectral cubes.
    """

    from sklearn.cluster import MiniBatchKMeans

    if n_clusters < 2:
        raise ValueError(
            "n_clusters must be at least 2."
        )

    if batch_size < 1:
        raise ValueError(
            "batch_size must be positive."
        )

    X, valid_mask = _prepare_spectra(cube, mask)

    if n_clusters > len(X):
        raise ValueError(
            "n_clusters exceeds the number of valid pixels."
        )

    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=batch_size,
        random_state=random_state,
        n_init=n_init,
    )

    model.fit(X)

    labels = model.predict(X)

    cluster_cube = _labels_to_cube(
        cube,
        labels,
        valid_mask,
    )

    return cluster_cube, model


# ============================================================
# DBSCAN
# ============================================================

def dbscan(
    cube: HyperspectralCube,
    eps: float = 0.5,
    min_samples: int = 5,
    metric: str = "euclidean",
    *,
    mask=None,
    max_samples: int | None = 20000,
):
    """
    Perform DBSCAN clustering.

    DBSCAN does not provide a general predict() method.
    Therefore, labels are only assigned to the pixels used
    during fitting.

    Pixels outside a sampled subset remain -1.

    For large hyperspectral cubes, use a smaller spatial mask
    or a suitable subset of pixels.
    """

    from sklearn.cluster import DBSCAN

    if eps <= 0:
        raise ValueError(
            "eps must be greater than 0."
        )

    if min_samples < 1:
        raise ValueError(
            "min_samples must be at least 1."
        )

    X, valid_mask = _prepare_spectra(cube, mask)

    _check_sample_limit(
        len(X),
        max_samples,
        "DBSCAN",
    )

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric=metric,
    )

    labels = model.fit_predict(X)

    cluster_cube = _labels_to_cube(
        cube,
        labels,
        valid_mask,
    )

    return cluster_cube, model


# ============================================================
# AGGLOMERATIVE CLUSTERING
# ============================================================

def agglomerative(
    cube: HyperspectralCube,
    n_clusters: int = 2,
    *,
    metric: str = "euclidean",
    linkage: str = "ward",
    mask=None,
    max_samples: int | None = 10000,
):
    """
    Perform Agglomerative Clustering.

    This algorithm does not provide a general predict() method.
    Only pixels included in fitting receive cluster labels.
    """

    from sklearn.cluster import AgglomerativeClustering

    if n_clusters < 2:
        raise ValueError(
            "n_clusters must be at least 2."
        )

    if linkage == "ward" and metric != "euclidean":
        raise ValueError(
            "Ward linkage only supports Euclidean distance."
        )

    X, valid_mask = _prepare_spectra(cube, mask)

    _check_sample_limit(
        len(X),
        max_samples,
        "Agglomerative clustering",
    )

    if n_clusters > len(X):
        raise ValueError(
            "n_clusters exceeds the number of valid pixels."
        )

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric=metric,
        linkage=linkage,
    )

    labels = model.fit_predict(X)

    cluster_cube = _labels_to_cube(
        cube,
        labels,
        valid_mask,
    )

    return cluster_cube, model


# ============================================================
# SPECTRAL CLUSTERING
# ============================================================

def spectral(
    cube: HyperspectralCube,
    n_clusters: int = 8,
    *,
    eigen_solver: str | None = None,
    affinity: str = "nearest_neighbors",
    assign_labels: str = "kmeans",
    random_state: int | None = 42,
    mask=None,
    max_samples: int | None = 5000,
    n_neighbors: int = 10,
):
    """
    Perform Spectral Clustering.

    Spectral clustering can be computationally expensive.
    It is restricted to max_samples by default.

    Only pixels used for fitting receive labels.
    """

    from sklearn.cluster import SpectralClustering

    if n_clusters < 2:
        raise ValueError(
            "n_clusters must be at least 2."
        )

    if n_neighbors < 1:
        raise ValueError(
            "n_neighbors must be positive."
        )

    X, valid_mask = _prepare_spectra(cube, mask)

    _check_sample_limit(
        len(X),
        max_samples,
        "Spectral clustering",
    )

    if n_clusters > len(X):
        raise ValueError(
            "n_clusters exceeds the number of valid pixels."
        )

    model = SpectralClustering(
        n_clusters=n_clusters,
        eigen_solver=eigen_solver,
        affinity=affinity,
        assign_labels=assign_labels,
        random_state=random_state,
        n_neighbors=n_neighbors,
    )

    labels = model.fit_predict(X)

    cluster_cube = _labels_to_cube(
        cube,
        labels,
        valid_mask,
    )

    return cluster_cube, model


# ============================================================
# GAUSSIAN MIXTURE MODEL
# ============================================================

def gaussian_mixture(
    cube: HyperspectralCube,
    n_components: int = 2,
    *,
    covariance_type: str = "full",
    random_state: int | None = 42,
    mask=None,
    max_fit_pixels: int | None = 20000,
    return_probabilities: bool = False,
):
    """
    Perform Gaussian Mixture clustering.

    When max_fit_pixels is specified, the model is fitted on
    a random subset and predicts all valid pixels.

    If return_probabilities=True, also returns a probability
    cube with shape (lines, samples, n_components).

    Returns
    -------
    cluster_cube, model

    or

    cluster_cube, model, probability_cube
    """

    from sklearn.mixture import GaussianMixture

    if n_components < 2:
        raise ValueError(
            "n_components must be at least 2."
        )

    X, valid_mask = _prepare_spectra(cube, mask)

    if n_components > len(X):
        raise ValueError(
            "n_components exceeds the number of valid pixels."
        )

    indices = _sample_indices(
        len(X),
        max_fit_pixels,
        random_state,
    )

    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
    )

    model.fit(X[indices])

    labels = model.predict(X)

    cluster_cube = _labels_to_cube(
        cube,
        labels,
        valid_mask,
    )

    if not return_probabilities:
        return cluster_cube, model

    probabilities = model.predict_proba(X)

    probability_data = np.full(
        (
            cube.lines,
            cube.samples,
            n_components,
        ),
        np.nan,
        dtype=np.float32,
    )

    probability_data[valid_mask] = probabilities

    probability_cube = cube._new_from_data(
        data=probability_data,
        wavelengths=np.arange(n_components),
        spectral_axis_name="Cluster probability",
    )

    return cluster_cube, model, probability_cube


# ============================================================
# CLUSTER STATISTICS
# ============================================================

def cluster_statistics(
    cube: HyperspectralCube,
    cluster_cube: HyperspectralCube,
):
    """
    Calculate cluster population and mean spectrum.

    Returns a dictionary containing:
        clusters
        total_pixels
        unassigned_pixels
    """

    labels = np.asarray(
        cluster_cube.data[:, :, 0]
    )

    data = np.asarray(cube.data)

    if labels.shape != data.shape[:2]:
        raise ValueError(
            "Cluster map dimensions do not match input cube."
        )

    cluster_ids = np.unique(
        labels[labels >= 0]
    )

    total_pixels = int(
        np.count_nonzero(labels >= 0)
    )

    results = []

    for cluster_id in cluster_ids:

        cluster_mask = labels == cluster_id

        spectra = data[cluster_mask].astype(
            np.float32,
            copy=False,
        )

        mean_spectrum = np.nanmean(
            spectra,
            axis=0,
        )

        results.append({
            "cluster": int(cluster_id),
            "pixel_count": int(
                np.count_nonzero(cluster_mask)
            ),
            "percentage": (
                100.0
                * np.count_nonzero(cluster_mask)
                / total_pixels
                if total_pixels else 0.0
            ),
            "mean_spectrum": mean_spectrum,
        })

    return {
        "clusters": results,
        "total_pixels": total_pixels,
        "unassigned_pixels": int(
            np.count_nonzero(labels < 0)
        ),
    }


# ============================================================
# CLUSTER EVALUATION
# ============================================================

def evaluate_clustering(
    X,
    labels,
    *,
    max_samples: int | None = 10000,
    random_state: int = 42,
):
    """
    Calculate standard clustering evaluation metrics.

    Metrics:
        - Silhouette score
        - Davies-Bouldin index
        - Calinski-Harabasz index

    Noise/unassigned labels (-1) are excluded.

    The metrics are calculated on a random subset if necessary.
    """

    from sklearn.metrics import (
        silhouette_score,
        davies_bouldin_score,
        calinski_harabasz_score,
    )

    X = np.asarray(X)
    labels = np.asarray(labels)

    if X.ndim != 2:
        raise ValueError(
            "X must have shape (pixels, bands)."
        )

    if labels.ndim != 1 or len(labels) != len(X):
        raise ValueError(
            "labels must be one-dimensional and match X."
        )

    valid = (
        (labels >= 0)
        & np.all(np.isfinite(X), axis=1)
    )

    X = X[valid]
    labels = labels[valid]

    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        raise ValueError(
            "At least two non-noise clusters are required."
        )

    if len(unique_labels) >= len(labels):
        raise ValueError(
            "Every pixel has a different label."
        )

    indices = _sample_indices(
        len(labels),
        max_samples,
        random_state,
    )

    X_eval = X[indices]
    labels_eval = labels[indices]

    if len(np.unique(labels_eval)) < 2:
        raise ValueError(
            "Evaluation subset contains fewer than two clusters. "
            "Increase max_samples."
        )

    if len(np.unique(labels_eval)) >= len(labels_eval):
        raise ValueError(
            "Evaluation subset has too few samples per cluster."
        )

    return {
        "silhouette": float(
            silhouette_score(
                X_eval,
                labels_eval,
            )
        ),
        "davies_bouldin": float(
            davies_bouldin_score(
                X_eval,
                labels_eval,
            )
        ),
        "calinski_harabasz": float(
            calinski_harabasz_score(
                X_eval,
                labels_eval,
            )
        ),
        "n_samples": int(len(X_eval)),
        "n_clusters": int(
            len(np.unique(labels_eval))
        ),
    }
