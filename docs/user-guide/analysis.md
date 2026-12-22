# Analysis

Analysis methods are exposed through `cube.analysis`. Most operations accept the
hyperspectral cube and return either numerical results or a new cube, depending on the
method.

## Descriptive analysis

```python
mean = cube.analysis.mean()
std = cube.analysis.std()
```

For summary statistics over the full cube, see the
[statistics guide](statistics.md).

## Dimensionality reduction

The following methods are available through the analysis interface:

```python
pca_cube, pca_model = cube.analysis.pca(n_components=3)
ica_cube, ica_model = cube.analysis.ica(n_components=3)
nmf_cube, nmf_model = cube.analysis.nmf(n_components=3)
svd_cube, svd_model = cube.analysis.truncated_svd(n_components=3)
```

These methods return a transformed cube and the fitted scikit-learn estimator. Install
the machine-learning dependencies first:

```bash
python -m pip install "hyperspectralspy[ml]"
```

Check the input data requirements of each estimator. In particular, NMF requires
non-negative input data.

## Clustering

Clustering methods include K-means, mini-batch K-means, agglomerative clustering,
Gaussian mixture models, spectral clustering and DBSCAN. Example:

```python
labels_cube, model = cube.analysis.kmeans(
    n_clusters=4,
    random_state=42,
)
```

The label cube stores cluster labels as a single-band spatial result. Noise labels from
DBSCAN are represented by -1. Clustering methods require the `ml` extra.

## Spectral derivatives and similarity

The analysis package also exposes spectral derivative and neighbour similarity utilities.
They can be imported directly:

```python
from hyperspectralspy.analysis import (
    first_derivative,
    second_derivative,
    neighbour_spectral_similarity,
)

first = first_derivative(cube.data, cube.wavelengths)
second = second_derivative(cube.data, cube.wavelengths)
```

Consult the API reference and function signatures for array shapes and options.

## Optical analysis

Tauc-style bandgap fitting is available through `cube.analysis.bandgap()`. Reflectance
mode uses pseudo-absorbance, while transmission mode requires a film thickness. The
method assumptions, fit-window options and result fields are described in the
[bandgap analysis guide](bandgap_analysis.md).

An exploratory reflectance-fringe thickness estimator is available through
`cube.analysis.thickness_envelope()`. Read the
[thickness mapping guide](thickness_mapping.md) before interpreting its outputs.
