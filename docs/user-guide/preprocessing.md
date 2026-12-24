# Preprocessing

Preprocessing is accessed through `cube.preprocess`. Operations are intended to
produce a new cube, leaving the input cube available for comparison and reproducibility.

## Normalisation

Normalisation rescales spectral data according to the selected method. The exact
normalisation method and its parameters should be chosen with the measurement units
and scientific question in mind.

```python
normalised = cube.preprocess.normalize()
```

Inspect the output range and compare representative spectra before using the result in
quantitative analysis. Normalisation can remove absolute intensity information.

## Spatial cropping

Crop a spatial region using half-open line and sample intervals:

```python
roi_cube = cube.preprocess.crop(
    lines=(100, 300),
    samples=(150, 450),
)
```

The example retains lines 100 through 299 and samples 150 through 449. The spectral
axis is retained.

## Clipping

Clipping can be used to limit extreme values before downstream analysis:

```python
clipped = cube.preprocess.clip()
```

Check the installed method signature for the supported limits and options. Do not clip
data simply to improve the appearance of a plot; clipping changes the values used in
subsequent calculations.

## Practical guidance

- Preserve the raw cube and work with returned cubes.
- Confirm the axis order is `(lines, samples, bands)`.
- Decide whether normalisation should be per spectrum, per band or global before
  comparing samples.
- Record all preprocessing settings with exported results.
- Avoid smoothing or filtering away narrow spectral features that may be scientifically
  meaningful.

Some geometric/image operations use the optional `image` dependencies. Install them
with `python -m pip install "hypespy[image]"` when needed.
