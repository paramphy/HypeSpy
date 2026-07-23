# Quick Start

Welcome to HyperspectralSpy!

This guide introduces the core workflow of the library by walking through a complete hyperspectral analysis session. In just a few minutes, you will learn how to:

- Load a hyperspectral dataset
- Explore the `HyperspectralCube`
- Visualize the data
- Access metadata
- Perform a simple analysis

By the end of this guide, you will understand the basic workflow that underpins the rest of the library.

---

## The HyperspectralSpy Workflow

Most analyses follow the same sequence:

```text
Load
  ↓
Explore
  ↓
Visualize
  ↓
Preprocess
  ↓
Analyze
  ↓
Interpret
```

Throughout the documentation, every example follows this workflow.

---

## Import the Library

Begin by importing HyperspectralSpy.

```python
import hyperspectralspy as hs
```

Throughout this documentation we use the conventional alias `hs`.

---

## Load a Hyperspectral Dataset

Load an ENVI dataset using the `load()` function.

```python
cube = hs.load("sample.hdr")
```

The returned object is a `HyperspectralCube`, which stores both the image data and its associated metadata.

---

## Inspect the Cube

Simply evaluating the object provides a concise summary.

```python
cube
```

Typical output might include:

```text
HyperspectralCube
-----------------
Dimensions : 512 × 512 pixels
Bands      : 224
Datatype   : float32
Sensor     : AVIRIS
Wavelength Range : 400–2500 nm
```

This summary allows you to quickly inspect a dataset before beginning any analysis.

---

## Access Basic Information

Most metadata is available as attributes of the cube.

```python
cube.shape

cube.bands

cube.wavelengths

cube.dtype
```

These attributes describe the spatial dimensions, spectral resolution, wavelength calibration, and data type.

---

## Display an RGB Image

A natural-color visualization can be generated directly from the hyperspectral cube.

```python
cube.plot.rgb()
```

HyperspectralSpy automatically selects appropriate wavelength bands for the red, green, and blue channels whenever possible.

---

## Display an Individual Spectral Band

Individual wavelength bands can also be displayed.

```python
cube.plot.band(50)
```

Band images are useful for inspecting spatial variations at specific wavelengths.

---

## Plot a Spectrum

Visualize the spectrum at a single pixel.

```python
cube.plot.spectrum(120, 85)
```

This displays reflectance or intensity as a function of wavelength.

---

## Basic Statistics

Compute simple statistics.

```python
cube.statistics.mean()

cube.statistics.std()
```

Many commonly used statistical operations are available through the `statistics` interface.

---

## Principal Component Analysis

Dimensionality reduction is available through the analysis module.

```python
scores, model = cube.analysis.pca(
    n_components=3
)
```

Principal Component Analysis (PCA) transforms hundreds of correlated spectral bands into a smaller number of components that capture most of the variance in the dataset.

---

## Save the Cube

Processed datasets can be saved for later use.

```python
cube.save("processed_cube")
```

The appropriate files are written automatically based on the selected output format.

---

## Next Steps

Congratulations!

You have completed your first HyperspectralSpy workflow.

Continue with the documentation to learn more about each stage of the analysis pipeline.

- **User Guide** – Learn the core concepts behind the library.
- **Visualization** – Explore RGB images, spectra, and interactive plotting.
- **Preprocessing** – Prepare datasets for analysis.
- **Analysis** – Perform dimensionality reduction and clustering.
- **Statistics** – Compute descriptive statistics and quality metrics.
- **API Reference** – Detailed documentation for every public class and function.