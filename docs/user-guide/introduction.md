# Introduction

Welcome to the User Guide.

This guide explains the core concepts behind HyperspectralSpy and introduces the workflow used throughout the library.

Unlike the API Reference, which documents individual classes and functions, the User Guide focuses on understanding how the different components work together to solve scientific problems.

---

## A Different Way of Working with Hyperspectral Data

Traditional hyperspectral analysis often begins with large multidimensional NumPy arrays.

While flexible, this approach quickly becomes difficult to manage as projects grow. Image data, wavelength calibration, metadata, preprocessing history, and analysis results are frequently stored separately, making workflows harder to reproduce and maintain.

HyperspectralSpy takes a different approach.

Instead of treating a hyperspectral dataset as a collection of arrays, the library represents it as a single scientific object.

```python
cube = hs.load("sample.hdr")
```

The returned object contains not only the image data, but also the metadata and the tools required to work with it.

---

## Everything Starts with a Cube

The `HyperspectralCube` is the central object in HyperspectralSpy.

Once a dataset has been loaded, almost every operation begins with the cube.

```text
HyperspectralCube
        │
        ├── Metadata
        ├── Visualization
        ├── Preprocessing
        ├── Analysis
        ├── Statistics
        └── Export
```

Rather than importing multiple independent modules, the cube provides a unified interface for scientific workflows.

---

## A Consistent Workflow

Most analyses follow the same sequence.

```text
Load Data

↓

Inspect Metadata

↓

Visualize

↓

Preprocess

↓

Analyze

↓

Interpret Results

↓

Save
```

This workflow is reflected throughout the design of HyperspectralSpy.

---

## Why an Object-Oriented Interface?

Grouping related functionality inside the cube provides several advantages.

- Metadata remains associated with the image data.
- The API is easier to discover.
- Workflows become more readable.
- Scientific analyses become easier to reproduce.
- New functionality can be added without changing the overall design.

For example,

```python
cube.plot.rgb()

cube.preprocess.normalize()

cube.analysis.pca()

cube.statistics.mean()
```

all operate on the same dataset while maintaining a consistent interface.

---

## The User Guide

The remainder of the User Guide explores each part of the workflow in detail.

The next chapter introduces the `HyperspectralCube` and explains how it represents hyperspectral datasets within HyperspectralSpy.