from __future__ import annotations

import numpy as np

from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture



from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hyperspectralspy.core import HyperspectralCube



def kmeans(
    cube: HyperspectralCube,
    n_clusters: int = 8,
    random_state=None,
):
    """
    Perform K-Means clustering on a hyperspectral cube.
    """

    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")

    # Convert cube to (pixels, bands)
    X = cube.data.reshape(-1, cube.bands)

    # Create sklearn model
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
    )

    # Cluster every pixel
    labels = model.fit_predict(X)

    # Convert back to image
    labels = labels.reshape(
        cube.lines,
        cube.samples,
        1,
    )

    cluster_cube = cube._new_from_data(
        data=labels,
        wavelengths=np.array([0]),
        spectral_axis_name="Cluster",
    )

    return cluster_cube, model

def dbscan(
    cube: HyperspectralCube,
    eps: float = 0.5,
    min_samples: int = 5,
    metric: str = "euclidean",
):
    """
    Perform DBSCAN clustering on a hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.
    eps : float
        Maximum distance between neighboring samples.
    min_samples : int
        Minimum number of samples to form a cluster.
    metric : str
        Distance metric used by DBSCAN.

    Returns
    -------
    HyperspectralCube
        Cube containing cluster labels.
    DBSCAN
        Fitted DBSCAN model.
    """

    if eps <= 0:
        raise ValueError("eps must be greater than 0.")

    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")

    # Convert cube into (pixels, bands)
    X = cube.data.reshape(-1, cube.bands)

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric=metric,
    )

    labels = model.fit_predict(X)

    labels = labels.reshape(
        cube.lines,
        cube.samples,
        1,
    )

    cluster_cube = cube._new_from_data(
        data=labels,
        wavelengths=np.array([0]),
        spectral_axis_name="Cluster",
    )

    return cluster_cube, model


def agglomerative(
    cube: HyperspectralCube,
    n_clusters: int = 2,
    *,
    metric: str = "euclidean",
    linkage: str = "ward",
):
    """
    Perform Agglomerative Clustering on a hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.
    n_clusters : int
        Number of clusters.
    metric : str
        Distance metric.
    linkage : str
        Linkage criterion.

    Returns
    -------
    HyperspectralCube
        Cube containing cluster labels.
    AgglomerativeClustering
        Fitted clustering model.
    """

    if n_clusters < 1:
        raise ValueError(
            "n_clusters must be at least 1."
        )

    if linkage == "ward" and metric != "euclidean":
        raise ValueError(
            "Ward linkage only supports the Euclidean metric."
        )

    X = cube.data.reshape(
        -1,
        cube.bands,
    )

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric=metric,
        linkage=linkage,
    )

    labels = model.fit_predict(X)

    labels = labels.reshape(
        cube.lines,
        cube.samples,
        1,
    )

    cluster_cube = cube._new_from_data(
        data=labels,
        wavelengths=np.array([0]),
        spectral_axis_name="Cluster",
    )

    return cluster_cube, model

def spectral(
    cube: HyperspectralCube,
    n_clusters: int = 8,
    *,
    eigen_solver: str | None = None,
    affinity: str = "nearest_neighbors",
    assign_labels: str = "kmeans",
    random_state: int | None = None,
):
    """
    Perform Spectral Clustering on a hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.
    n_clusters : int
        Number of clusters.
    eigen_solver : str, optional
        Eigenvalue decomposition strategy.
    affinity : str
        Method for constructing the affinity matrix.
    assign_labels : str
        Strategy for assigning cluster labels.
    random_state : int, optional
        Random seed.

    Returns
    -------
    HyperspectralCube
        Cube containing cluster labels.
    SpectralClustering
        Fitted clustering model.
    """

    if n_clusters < 1:
        raise ValueError(
            "n_clusters must be at least 1."
        )

    X = cube.data.reshape(
        -1,
        cube.bands,
    )

    model = SpectralClustering(
        n_clusters=n_clusters,
        eigen_solver=eigen_solver,
        affinity=affinity,
        assign_labels=assign_labels,
        random_state=random_state,
    )

    labels = model.fit_predict(X)

    labels = labels.reshape(
        cube.lines,
        cube.samples,
        1,
    )

    cluster_cube = cube._new_from_data(
        data=labels,
        wavelengths=np.array([0]),
        spectral_axis_name="Cluster",
    )

    return cluster_cube, model

def gaussian_mixture(
    cube: HyperspectralCube,
    n_components: int = 2,
    *,
    covariance_type: str = "full",
    random_state: int | None = None,
):
    """
    Perform Gaussian Mixture clustering.

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.
    n_components : int
        Number of Gaussian components.
    covariance_type : str
        Covariance model.
    random_state : int, optional
        Random seed.

    Returns
    -------
    HyperspectralCube
        Cube containing cluster labels.
    GaussianMixture
        Fitted model.
    """

    if n_components < 1:
        raise ValueError(
            "n_components must be at least 1."
        )

    X = cube.data.reshape(
        -1,
        cube.bands,
    )

    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
    )

    labels = model.fit_predict(X)

    labels = labels.reshape(
        cube.lines,
        cube.samples,
        1,
    )

    cluster_cube = cube._new_from_data(
        data=labels,
        wavelengths=np.array([0]),
        spectral_axis_name="Cluster",
    )

    return cluster_cube, model