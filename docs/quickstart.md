# Quick start

This example demonstrates the core workflow: load an ENVI cube, inspect it, visualise
spectral information and run basic analysis.

## Load a dataset

An ENVI dataset normally consists of a header and a matching binary file:

```text
sample.hdr
sample.bil
```

```python
import hyperspectralspy as hs

cube = hs.load("sample.hdr")
print(cube)
print(cube.shape)          # (lines, samples, bands)
print(cube.spectral_range)
```

## Visualise the cube

```python
rgb_fig, rgb_ax = cube.plot.rgb()
band_fig, band_ax = cube.plot.band(50)
spectrum_fig, spectrum_ax = cube.plot.spectrum(100, 150)
```

Plot methods return Matplotlib figure and axes objects. Save a figure with
`fig.savefig(...)`.

## Compute statistics

```python
mean = cube.statistics.mean()
std = cube.statistics.std()
```

## Preprocess

```python
normalised = cube.preprocess.normalize()
cropped = normalised.preprocess.crop(
    lines=(0, 100),
    samples=(0, 100),
)
```

These operations return new cubes; the original data is not modified.

## Run PCA

PCA and other scikit-learn-based analysis require the `ml` extra:

```bash
python -m pip install "hyperspectralspy[ml]"
```

```python
pca_cube, model = cube.analysis.pca(n_components=3)
print(model.explained_variance_ratio_)
```

Continue to the [user guide](user-guide/introduction.md) for more detail on loading,
metadata, preprocessing, visualisation and scientific analysis.
