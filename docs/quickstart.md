# Quick start

This example demonstrates a basic workflow: load an ENVI cube, inspect it, visualise
spectral information and run analysis.

## Load a dataset

An ENVI dataset normally consists of a header and a matching binary file:

```text
sample.hdr
sample.bil
```

```python
import hypespy as hs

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
normalised = cube.preprocess.normalize(method="minmax")
cropped = normalised.preprocess.crop(
    lines=(0, 100),
    samples=(0, 100),
)
```

## Run PCA

PCA and other scikit-learn-based analysis require the `ml` extra:

```bash
python -m pip install "hypespy[ml]"
```

```python
pca_cube, model = cube.analysis.pca(n_components=3)
print(model.explained_variance_ratio_)
```

## Estimate a bandgap

Tauc-style fitting is available through the analysis interface. Reflection mode returns
a pseudo-bandgap based on pseudo-absorbance:

```python
bandgap = cube.analysis.bandgap(
    method="reflection",
    transition="direct_allowed",
    fit_range_eV=(2.0, 3.0),
)
```

Inspect the returned `bandgap.bandgap_eV`, `bandgap.r_squared` and
`bandgap.accepted_mask`. Read the full
[bandgap analysis guide](user-guide/bandgap_analysis.md) before interpreting the
estimate physically.

Continue to the [user guide](user-guide/introduction.md) for more detail.
