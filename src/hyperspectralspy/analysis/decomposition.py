"""
Matrix decomposition algorithms for HyperspectralSpy.

This module provides dimensionality reduction and matrix
decomposition algorithms for hyperspectral data.

Currently implemented
---------------------
- Principal Component Analysis (PCA)

Planned
-------
- Non-negative Matrix Factorization (NMF)
- Independent Component Analysis (ICA)
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import NMF, PCA, FastICA, TruncatedSVD


def _flatten_cube(cube):
    """
    Flatten a hyperspectral cube into a 2D matrix.

    Parameters
    ----------
    cube : HyperspectralCube

    Returns
    -------
    ndarray
        Array of shape (pixels, bands)
    """
    lines, samples, bands = cube.shape

    return cube.data.reshape(lines * samples, bands)


def _scores_to_cube(cube, scores):
    """
    Convert PCA scores back into a HyperspectralCube.

    Parameters
    ----------
    cube : HyperspectralCube

    scores : ndarray
        PCA scores of shape (pixels, components)

    Returns
    -------
    HyperspectralCube
    """
    lines, samples, _ = cube.shape

    data = scores.reshape(lines, samples, -1)

    return cube._new_from_data(
        data=data,
        wavelengths=np.arange(data.shape[2]),
    )


def pca(
    cube,
    n_components=3,
    whiten=False,
    random_state=None,
    mask=None,
):
    """
    Perform Principal Component Analysis (PCA).

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    n_components : int, default=3
        Number of principal components to compute.

    whiten : bool, default=False
        Whether to whiten the projected components.

    random_state : int or None, default=None
        Random seed passed to scikit-learn.

    mask : ndarray of bool, optional
        Spatial mask with shape (lines, samples). Only masked, fully finite
        spectra are used to fit PCA. Scores outside the retained mask are NaN.

    Returns
    -------
    scores_cube : HyperspectralCube
        Cube containing the PCA scores. The spectral axis represents
        principal components rather than wavelengths.

    model : sklearn.decomposition.PCA
        The fitted PCA model.
    """

    lines, samples, bands = cube.shape

    if not 1 <= n_components <= bands:
        raise ValueError(f"n_components must be between 1 and {bands}.")

    # Fit only complete spectra. PCA cannot consume NaNs; keeping the
    # spatial score cube while excluding invalid pixels makes masking explicit.
    X = _flatten_cube(cube)
    valid = np.all(np.isfinite(X), axis=1)
    if mask is not None:
        spatial_mask = np.asarray(mask, dtype=bool)
        if spatial_mask.shape != (lines, samples):
            raise ValueError("mask shape must match cube spatial dimensions.")
        valid &= spatial_mask.ravel()
    if valid.sum() < n_components:
        raise ValueError("At least n_components valid spectra are required for PCA.")

    # Fit PCA
    model = PCA(
        n_components=n_components,
        whiten=whiten,
        random_state=random_state,
    )

    fitted_scores = model.fit_transform(X[valid])
    scores = np.full((lines * samples, n_components), np.nan, dtype=fitted_scores.dtype)
    scores[valid] = fitted_scores

    # Reshape scores back into cube format
    scores = scores.reshape(lines, samples, n_components)

    # Create a new HyperspectralCube
    scores_cube = cube._new_from_data(
        data=scores,
        wavelengths=np.arange(1, n_components + 1),
        spectral_axis_name="Principal Component",
    )

    return scores_cube, model


def nmf(
    cube,
    n_components=3,
    init="nndsvda",
    solver="cd",
    beta_loss="frobenius",
    max_iter=200,
    random_state=None,
):
    """
    Perform Non-negative Matrix Factorization (NMF).

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    n_components : int, default=3
        Number of latent components.

    init : str, default="nndsvda"
        Initialization method.

    solver : {"cd", "mu"}, default="cd"
        Numerical solver.

    beta_loss : str, default="frobenius"
        Beta divergence used when solver="mu".

    max_iter : int, default=200
        Maximum number of iterations.

    random_state : int or None, default=None
        Random seed passed to scikit-learn.

    Returns
    -------
    scores_cube : HyperspectralCube
        Cube containing the NMF component scores. The spectral axis
        represents NMF components rather than wavelengths.

    model : sklearn.decomposition.NMF
        The fitted NMF model.
    """

    lines, samples, bands = cube.shape

    if not 1 <= n_components <= bands:
        raise ValueError(f"n_components must be between 1 and {bands}.")

    # NMF requires non-negative data
    if np.any(cube.data < 0):
        raise ValueError("NMF requires non-negative input data.")

    # Convert cube to (pixels, bands)
    X = _flatten_cube(cube)

    # Fit NMF
    model = NMF(
        n_components=n_components,
        init=init,
        solver=solver,
        beta_loss=beta_loss,
        max_iter=max_iter,
        random_state=random_state,
    )

    scores = model.fit_transform(X)

    # Reshape scores back into cube format
    scores = scores.reshape(lines, samples, n_components)

    # Create a new HyperspectralCube
    scores_cube = cube._new_from_data(
        data=scores,
        wavelengths=np.arange(1, n_components + 1),
        spectral_axis_name="NMF Component",
    )

    return scores_cube, model


def ica(
    cube,
    n_components=3,
    algorithm="parallel",
    whiten="unit-variance",
    max_iter=200,
    tol=1e-4,
    random_state=None,
):
    """
    Perform Independent Component Analysis (ICA).

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    n_components : int, default=3
        Number of independent components.

    algorithm : {"parallel", "deflation"}, default="parallel"
        ICA algorithm to use.

    whiten : {"unit-variance", "arbitrary-variance"} or bool,
        default="unit-variance"
        Whitening strategy.

    max_iter : int, default=200
        Maximum number of iterations.

    tol : float, default=1e-4
        Convergence tolerance.

    random_state : int or None, default=None
        Random seed passed to scikit-learn.

    Returns
    -------
    scores_cube : HyperspectralCube
        Cube containing the independent component scores. The spectral
        axis represents independent components rather than wavelengths.

    model : sklearn.decomposition.FastICA
        The fitted ICA model.
    """

    lines, samples, bands = cube.shape

    if not 1 <= n_components <= bands:
        raise ValueError(f"n_components must be between 1 and {bands}.")

    # Convert cube to (pixels, bands)
    X = _flatten_cube(cube)

    # Fit ICA
    model = FastICA(
        n_components=n_components,
        algorithm=algorithm,
        whiten=whiten,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )

    scores = model.fit_transform(X)

    # Reshape scores back into cube format
    scores = scores.reshape(lines, samples, n_components)

    # Create a new HyperspectralCube
    scores_cube = cube._new_from_data(
        data=scores,
        wavelengths=np.arange(1, n_components + 1),
        spectral_axis_name="Independent Component",
    )

    return scores_cube, model


def truncated_svd(
    cube,
    n_components=3,
    algorithm="randomized",
    n_iter=5,
    random_state=None,
):
    """
    Perform Truncated Singular Value Decomposition (Truncated SVD).

    Parameters
    ----------
    cube : HyperspectralCube
        Input hyperspectral cube.

    n_components : int, default=3
        Number of singular vectors to compute.

    algorithm : {"randomized", "arpack"}, default="randomized"
        SVD solver to use.

    n_iter : int, default=5
        Number of iterations for randomized SVD.

    random_state : int or None, default=None
        Random seed passed to scikit-learn.

    Returns
    -------
    scores_cube : HyperspectralCube
        Cube containing the truncated SVD scores. The spectral axis
        represents SVD components rather than wavelengths.

    model : sklearn.decomposition.TruncatedSVD
        The fitted TruncatedSVD model.
    """

    lines, samples, bands = cube.shape

    if not 1 <= n_components <= bands:
        raise ValueError(f"n_components must be between 1 and {bands}.")

    # Convert cube to (pixels, bands)
    X = _flatten_cube(cube)

    # Fit Truncated SVD
    model = TruncatedSVD(
        n_components=n_components,
        algorithm=algorithm,
        n_iter=n_iter,
        random_state=random_state,
    )

    scores = model.fit_transform(X)

    # Reshape scores back into cube format
    scores = scores.reshape(lines, samples, n_components)

    # Create a new HyperspectralCube
    scores_cube = cube._new_from_data(
        data=scores,
        wavelengths=np.arange(1, n_components + 1),
        spectral_axis_name="SVD Component",
    )

    return scores_cube, model
