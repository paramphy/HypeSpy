# The HyperspectralCube

The `HyperspectralCube` is the central object in HyperspectralSpy. Every workflow begins by loading a dataset into a cube, and almost every operation in the library is performed through this object.

Rather than treating hyperspectral data as a collection of unrelated arrays, HyperspectralSpy represents the dataset as a single scientific object that combines image data, metadata, and analysis tools into a unified interface.

If you understand the `HyperspectralCube`, you understand the design philosophy of HyperspectralSpy.

---

## What is a Hyperspectral Cube?

A hyperspectral image is fundamentally different from a conventional RGB image.

A standard colour image records three values for every pixel:

- Red
- Green
- Blue

A hyperspectral image records hundreds of spectral measurements for every pixel.

Instead of three channels, every pixel contains an entire spectrum.

```text
RGB Image

Height × Width × 3
```

```text
Hyperspectral Image

Height × Width × Bands
```

where *Bands* may range from tens to several hundreds of wavelength measurements.

---

## The Three Dimensions

A hyperspectral cube consists of three dimensions.

```text
                Spectral Axis
                     ▲
                     │
                     │
                     │
                     │
                     │
                     └───────────────

Spatial X ─────────────────────────▶

Spatial Y
```

The dimensions represent:

| Dimension | Description |
|------------|-------------|
| Height | Spatial dimension (rows) |
| Width | Spatial dimension (columns) |
| Bands | Spectral dimension (wavelengths) |

Every pixel therefore contains a complete spectrum.

---

## Loading a Cube

Loading data creates a `HyperspectralCube`.

```python
import hyperspectralspy as hs

cube = hs.load("sample.hdr")
```

The returned object represents the complete dataset.

---

## Inspecting the Cube

Simply displaying the object provides a concise summary.

```python
cube
```

Example output:

```text
HyperspectralCube
-----------------
Shape        : (512, 512, 224)
Bands        : 224
Datatype     : float32
Sensor        : AVIRIS
Wavelengths  : 400–2500 nm
```

This summary provides a quick overview of the dataset before analysis begins.

---

## The Cube Stores More Than Image Data

Unlike a plain NumPy array, the cube stores both the image data and its associated metadata.

Typical information includes:

- image dimensions
- wavelength calibration
- data type
- sensor information
- acquisition metadata
- spatial resolution
- user-defined metadata

Keeping this information together reduces errors and improves reproducibility.

---

## Accessing Cube Properties

The most commonly used properties are available directly from the cube.

```python
cube.shape

cube.height

cube.width

cube.bands

cube.dtype

cube.wavelengths
```

These properties describe the structure of the dataset without modifying it.

---

## Working with the Cube

Most functionality is organized around the cube itself.

For example,

```python
cube.plot.rgb()
```

creates an RGB visualization.

```python
cube.preprocess.normalize()
```

normalizes the spectral data.

```python
cube.analysis.pca()
```

performs Principal Component Analysis.

```python
cube.statistics.mean()
```

computes descriptive statistics.

Notice that every operation starts from the same object.

This consistency is one of the defining characteristics of HyperspectralSpy.

---

## Why Use an Object Instead of Arrays?

Many hyperspectral workflows are written as collections of NumPy arrays.

While this approach is flexible, it often separates image data from metadata and analysis code, making workflows increasingly difficult to manage.

The `HyperspectralCube` keeps everything together.

Instead of

```python
image

wavelengths

metadata

rgb_image

pca_scores

cluster_labels
```

being stored independently,

the cube acts as a central container for scientific analysis.

This provides:

- cleaner code
- improved readability
- better reproducibility
- easier debugging
- a more discoverable API

---

## The HyperspectralSpy Workflow

Almost every analysis follows the same sequence.

```text
Load Cube
      │
      ▼
Inspect
      │
      ▼
Visualize
      │
      ▼
Preprocess
      │
      ▼
Analyze
      │
      ▼
Interpret
      │
      ▼
Save Results
```

Because every step operates on the same object, workflows remain consistent regardless of the analysis being performed.

---

## Best Practices

The following recommendations are encouraged when working with HyperspectralSpy.

- Keep data inside the `HyperspectralCube` whenever possible.
- Access metadata through the cube rather than maintaining separate variables.
- Perform preprocessing before advanced analysis.
- Preserve wavelength information throughout your workflow.
- Save processed datasets together with their metadata.

Following these practices makes analyses easier to reproduce and share.

---

## Summary

The `HyperspectralCube` is the foundation of HyperspectralSpy.

It represents more than a multidimensional array—it is a scientific object that combines image data, metadata, visualization, preprocessing, analysis, statistics, and export capabilities within a single, coherent interface.

Understanding this object provides the conceptual foundation for the rest of the library.

---

## Next Steps

Now that you understand the role of the `HyperspectralCube`, continue with the next chapter:

- **Loading Data** — Learn how to read hyperspectral datasets from supported file formats.