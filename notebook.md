# HyperspectralSpy Development Notebook

---

## Project

HyperspectralSpy

**Start Date:** 15 July 2026

**Current Version:** Pre-Alpha (v0.0.0)

---

# Entry 001

## Vision

Develop an open-source Python framework for reproducible hyperspectral image analysis.

The framework is inspired by RamanSPy but is designed specifically for hyperspectral imaging.

The goal is not to replace existing scientific libraries, but to provide a unified and object-oriented workflow for loading, processing, analyzing, visualizing, and interpreting hyperspectral datasets.

---

## Core Principles

1. Object-oriented architecture.
2. Reproducible analysis.
3. Immutable processing workflow where possible.
4. Modular design.
5. Reuse mature scientific libraries.
6. Extensible through plugins.
7. Well-tested and documented.

---

## Long-Term Modules

- Core
- IO
- Preprocessing
- Image Analysis
- Spectral Analysis
- Machine Learning
- Visualization
- Pipelines
- Plugins
- Utilities

---

## First Milestone

Design the `HyperspectralCube` object.

No implementation until the architecture is finalized.

The `HyperspectralCube` will become the foundation of the framework. Every algorithm should operate on this object.

---

## Notes

The project will prioritize software architecture over rapid feature development. Each component will be designed, reviewed, documented, and tested before implementation.

# HyperspectralSpy Development Notebook

**Date:** 2026-07-17

---

# Development Session Summary

Today's work focused on designing the foundation of the HyperspectralSpy package. Rather than implementing isolated functions, the emphasis was placed on creating a clean, maintainable architecture suitable for an open-source scientific library.

## Objectives

- Design the package architecture
- Build the IO module foundation
- Build the Core module foundation
- Design the ENVI reader architecture
- Prepare the project for future development

---

# Package Structure

Current project structure:

```text
src/
└── hyperspectralspy/
    ├── core/
    │   ├── __init__.py
    │   └── cube.py
    │
    └── io/
        ├── __init__.py
        ├── base.py
        ├── constants.py
        ├── exceptions.py
        ├── models.py
        └── envi.py
```

---

# Files Completed

## IO Module

### __init__.py

- Public API for the IO package
- Exposes ENVIReader

---

### base.py

Implemented the abstract BaseReader class.

Features:

- Abstract base class
- pathlib support
- Common read() interface
- Foundation for future readers

Future readers:

- ENVI
- TIFF
- HDF5
- NumPy
- NeXus

---

### constants.py

Centralized ENVI constants.

Contains:

- ENVI_DTYPE_MAP
- SUPPORTED_INTERLEAVES
- REQUIRED_HEADER_FIELDS
- DEFAULT_BYTE_ORDER

Purpose:

- Avoid magic values
- Easier maintenance
- Centralized specification

---

### exceptions.py

Designed custom exception hierarchy.

Hierarchy:

```
Exception
    └── HyperspectralSpyIOError
            ├── MissingFileError
            ├── InvalidHeaderError
            ├── UnsupportedDataTypeError
            ├── UnsupportedInterleaveError
            └── FileFormatError
```

Purpose:

- Meaningful error messages
- Easier debugging
- Consistent error handling

---

### models.py

Created ENVIHeader dataclass.

Contains:

- lines
- samples
- bands
- interleave
- data_type
- wavelengths
- byte_order
- header_offset
- attributes

Convenience properties:

- shape
- dtype

Design decision:

Standard ENVI fields are stored as typed attributes.

Vendor-specific fields are stored inside:

```python
attributes: dict
```

This keeps the model extensible.

---

### envi.py

The ENVI reader was designed in four logical sections.

Implemented:

#### Section 1

- ENVIReader
- constructor
- automatic file discovery
- support for

  - .hdr
  - .bil
  - .bsq
  - .bip

---

#### Section 2

Header parsing

Implemented:

- read()
- _read_header()
- _parse_header()
- _parse_wavelengths()

Produces:

```
ENVIHeader
```

---

#### Section 3

Binary reading

Implemented:

- _validate_header()
- _read_binary()

Supports

- BIL
- BSQ
- BIP

Features:

- dtype conversion
- byte order handling
- reshape
- transpose
- consistency checking

---

#### Section 4

Completed the loading pipeline.

Workflow:

```
read()

↓

_read_header()

↓

_validate_header()

↓

_read_binary()

↓

HyperspectralCube
```

The reader now returns

```
HyperspectralCube
```

instead of raw NumPy arrays.

---

# Core Module

## __init__.py

Public API

Exports

```
HyperspectralCube
```

---

## cube.py

Designed the central object of the library.

Implemented

Properties

- shape
- dtype
- n_lines
- n_samples
- n_bands

Methods

- band()
- spectrum()
- mean_spectrum()
- copy()

Validation

- cube dimensionality
- wavelength dimensionality
- wavelength count

Design philosophy

HyperspectralCube is a data container.

Advanced algorithms will live in dedicated modules.

---

# Important Architectural Decisions

## 1.

The library returns

```
HyperspectralCube
```

instead of

```
(data, header)
```

Reason:

Cleaner public API.

---

## 2.

The IO module depends on Core.

Dependency graph:

```
Core

↓

IO

↓

Readers
```

Core remains independent.

---

## 3.

Visualization will NOT be implemented inside HyperspectralCube.

Future modules:

```
visualization/
preprocessing/
analysis/
ml/
segmentation/
```

---

## 4.

Every file will be developed incrementally.

Workflow:

- one file
- review
- continue

instead of generating hundreds of lines at once.

---

# Current Status

Completed

```
core/
    __init__.py
    cube.py

io/
    __init__.py
    base.py
    constants.py
    exceptions.py
    models.py
    envi.py
```

---

# Planned Development

Next development session

## Package API

Create

```
hyperspectralspy/__init__.py
```

Expose

```
import hyperspectralspy as hs
```

---

## Loader

Implement

```
hs.load(...)
```

Automatic reader selection.

---

## Visualization

Create

```
visualization/
```

Functions

- RGB
- band images
- spectra
- interactive viewer

---

## ENVI Testing

Test

- BIL
- BSQ
- BIP

Validation

- malformed headers
- incorrect dimensions
- unsupported data types
- byte order

---

## Unit Tests

Begin writing

```
pytest
```

test suite.

---

# Notes

The project has now moved beyond prototype code.

The architecture has been established and future development will focus on expanding functionality while preserving a stable and maintainable API suitable for open-source release and publication on PyPI.


# HyperspectralSpy Development Notebook

**Date:** 20 July 2026

## Project Status

Today's work focused on expanding the core capabilities of HyperspectralSpy and establishing the software architecture for future development. The library is now progressing from a collection of analysis utilities into a structured and maintainable scientific Python package.

---

# Version Milestone

Current development target:

**HyperspectralSpy v0.1**

This version establishes the core framework of the library, including data handling, visualization, statistical analysis, preprocessing, and the initial software testing infrastructure.

---

# Features Implemented

## Core Improvements

### HyperspectralCube

Implemented a deep copy functionality using Python's `copy.deepcopy()`.

```python
cube2 = cube.copy()
```

The copied object is completely independent from the original cube, making it suitable for immutable preprocessing operations.

---

## Analysis Module

Completed the statistical analysis module.

Implemented:

- Mean
- Standard Deviation
- Minimum
- Maximum
- Median
- Percentile

Public API:

```python
cube.analysis.mean()

cube.analysis.std()

cube.analysis.min()

cube.analysis.max()

cube.analysis.median()

cube.analysis.percentile(95)
```

All methods were verified against NumPy implementations.

---

## Preprocessing Module

Created the preprocessing framework.

Current structure:

```
preprocessing/
│
├── __init__.py
├── processor.py
├── normalize.py
├── crop.py
├── clip.py
└── smooth.py (planned)
```

### Implemented

#### Normalize

Implemented Min-Max normalization.

```python
cube2 = cube.preprocess.normalize()
```

Features:

- Returns a new cube
- Original cube remains unchanged
- Data scaled between 0 and 1
- Metadata preserved

---

#### Crop

Implemented multidimensional cropping.

Supports:

```python
cube.preprocess.crop(
    lines=(100,400),
    samples=(50,300),
    bands=(20,120)
)
```

Features:

- Spatial cropping
- Spectral cropping
- Automatic wavelength vector update
- Returns new cube

---

#### Clip

Implemented intensity clipping.

```python
cube.preprocess.clip(
    min=0,
    max=1
)
```

Supports:

- Lower limit
- Upper limit
- Validation of clipping limits
- Immutable processing

---

# Current Library Structure

```
HyperspectralSpy
│
├── IO
│
├── Core
│
├── Visualization
│   ├── band
│   ├── rgb
│   └── spectrum
│
├── Analysis
│   └── statistics
│
└── Preprocessing
    ├── normalize
    ├── crop
    ├── clip
    └── smooth (planned)
```

---

# Software Quality

A major focus today was introducing automated software testing.

## Pytest

Successfully installed pytest.

Verified:

- pytest installation
- test discovery
- passing tests
- failing tests
- command line execution

First successful tests were executed using

```bash
pytest
```

This marks the beginning of adopting professional software engineering practices within the project.

---

# Future Testing Structure

Planned project layout:

```
tests/
│
├── conftest.py
├── test_cube.py
├── test_plot.py
├── test_analysis.py
├── test_normalize.py
├── test_crop.py
├── test_clip.py
└── data/
```

Testing philosophy:

- Test the public API
- Compare statistical methods against NumPy
- Verify preprocessing returns independent cube objects
- Preserve metadata throughout processing
- Build tests before adding new features

---

# Continuous Integration

Planning has begun for GitHub Actions.

Future workflow:

```
Push to GitHub
        ↓
GitHub Actions
        ↓
Install package
        ↓
Run pytest
        ↓
Automatic validation
```

This will provide continuous integration for every future commit.

---

# Lessons Learned

Today's work highlighted the importance of designing software for long-term maintainability rather than only implementing features.

Key architectural principles adopted:

- Immutable preprocessing operations
- Modular package structure
- Consistent public API
- Automated testing
- Future continuous integration

These principles will support future expansion into advanced hyperspectral analysis, machine learning, and self-driving laboratory workflows.

---

# Next Development Session

Primary objectives:

1. Learn pytest fixtures (`conftest.py`)
2. Build the first real HyperspectralSpy test suite
3. Test:
   - HyperspectralCube
   - Analysis
   - Preprocessing
4. Configure GitHub Actions
5. Establish automated continuous integration

Feature development (e.g., smoothing and advanced preprocessing) will resume after the testing infrastructure is complete.

---

# Summary

Today's session marked an important transition in the development of HyperspectralSpy.

The library now includes:

- Core data structures
- Visualization
- Statistical analysis
- Fundamental preprocessing
- Initial automated testing

The next phase will focus on software quality, reproducibility, and continuous integration before expanding the analytical capabilities of the library.

# HyperspectralSpy Development Log

## Date
2026-07-22

---

# Spectral Preprocessing Module

## Overview

Implemented the initial **Spectral Preprocessing** framework for HyperspectralSpy. Unlike geometric preprocessing, spectral preprocessing operates **only along the spectral (wavelength) dimension** of the hyperspectral cube. Spatial information is intentionally preserved.

The preprocessing architecture is now divided into three categories:

```
Preprocessing
│
├── Geometric
│
├── Spectral
│
└── Spatial (planned)
```

Current development focuses on the **Spectral** module.

---

# New Package Structure

Created a dedicated spectral preprocessing package.

```
preprocessing/
│
├── geometric/
│
├── spectral/
│   ├── __init__.py
│   ├── smooth.py
│   ├── savitzky_golay.py
│   ├── gaussian.py
│   ├── median.py
│   └── moving_average.py
│
└── spatial/
```

---

# Spectral Smoothing Dispatcher

Implemented `smooth.py` as the public API for spectral smoothing.

Supported methods:

- Savitzky-Golay
- Gaussian
- Median
- Moving Average

Example:

```python
cube2 = cube.preprocess.smooth(
    method="savitzky_golay",
    window_length=11,
    polyorder=2,
)
```

The dispatcher validates the selected method and forwards all keyword arguments to the corresponding smoothing algorithm.

---

# Implemented Algorithms

## Savitzky-Golay

Implemented using

```python
scipy.signal.savgol_filter
```

Validation:

- positive window length
- odd window length
- polynomial order less than window length
- window length not exceeding number of spectral bands

---

## Gaussian Smoothing

Implemented using

```python
scipy.ndimage.gaussian_filter1d
```

Validation:

- sigma > 0

---

## Median Smoothing

Implemented using

```python
scipy.ndimage.median_filter
```

Configured to filter only the spectral axis.

Validation:

- positive size
- odd size
- size ≤ number of spectral bands

---

## Moving Average

Implemented using

```python
scipy.ndimage.uniform_filter1d
```

Configured to smooth only the spectral axis.

Validation:

- positive size
- odd size
- size ≤ number of spectral bands

---

# Design Decisions

Established several important design principles for spectral preprocessing.

### Spectral axis only

All smoothing algorithms operate exclusively along

```
axis = 2
```

representing the wavelength dimension.

Spatial information is preserved.

---

### Public API

Users interact only through

```python
cube.preprocess.smooth(...)
```

rather than calling individual algorithm implementations directly.

---

### Scientific Data Handling

Spectral preprocessing is expected to produce floating-point output.

This is intentional because spectral operations (e.g., smoothing, derivatives, SNV, MSC) naturally generate non-integer values.

Geometric preprocessing continues to preserve the original data type.

---

# Cube Construction Refactoring

Resolved circular import issues by refactoring preprocessing modules.

Added an internal helper to `HyperspectralCube`:

```python
_new_from_data()
```

All preprocessing algorithms now construct new cubes through this helper instead of directly instantiating `HyperspectralCube`.

Benefits:

- Eliminates circular imports
- Removes duplicated construction code
- Centralizes cube creation logic
- Simplifies future preprocessing implementations

---

# Testing Framework

Reorganized preprocessing tests into functional modules.

```
tests/
│
├── preprocessing/
│   ├── test_geometric.py
│   ├── test_spectral.py
│   └── test_spatial.py
```

Implemented reusable testing utilities.

### conftest.py

Provides shared fixtures for the synthetic hyperspectral cube.

### helpers.py

Implemented reusable assertions including:

- assert_new_cube()
- assert_shape_preserved()
- assert_wavelengths_preserved()
- assert_metadata_preserved()
- assert_name_preserved()
- assert_original_data_unchanged()
- assert_data_changed()
- assert_band_count_preserved()
- assert_spatial_shape_preserved()

This significantly reduces duplicated test code and standardizes preprocessing validation.

---

# Spectral Test Coverage

Implemented tests for

- Savitzky-Golay
- Gaussian
- Median
- Moving Average
- Dispatcher

Validation includes:

- new cube returned
- original cube unchanged
- metadata preserved
- wavelengths preserved
- spatial dimensions preserved
- band count preserved
- invalid parameter handling
- unknown smoothing methods
- case-insensitive dispatcher

---

# Bug Fixes

Resolved several architectural issues during implementation.

### Circular imports

Refactored preprocessing modules to avoid importing `HyperspectralCube` during module initialization.

---

### Module/function imports

Updated preprocessing package imports to expose functions rather than modules.

---

### Cube creation

Centralized cube creation through `_new_from_data()`.

---

### Data type expectations

Updated testing strategy to reflect that spectral preprocessing produces floating-point output, which is scientifically correct for spectroscopy workflows.

---

# Current Project Status

## Completed

- ENVI reader
- HyperspectralCube
- Visualization
- Statistics
- Geometric preprocessing
- Spectral smoothing framework
- Spectral preprocessing test suite
- Shared testing utilities
- GitHub Actions passing

---

# Next Development Steps

1. Spectral derivatives
2. Spectral normalization methods
3. Baseline correction
4. SNV
5. MSC
6. Spatial preprocessing module
7. Documentation and examples
8. Preparation for first PyPI release


# Development Notebook
## Date: 22 July 2026

---

# Objective

Today's objective was to complete the remaining preprocessing work, redesign the analysis architecture, implement the first analysis algorithms, and establish a comprehensive testing framework.

---

# 1. Preprocessing Module Completed

The preprocessing package has now reached a stable state suitable for the first public release.

## Spectral preprocessing completed

### Smoothing
- Savitzky-Golay
- Gaussian
- Median
- Moving Average

### Spectral Derivatives
- Savitzky-Golay derivative
- First derivative
- Second derivative
- Parameter validation

### Spectral Normalization
- Min-Max normalization
- Maximum normalization
- Vector normalization
- Area normalization

### Scatter Correction
- Standard Normal Variate (SNV)
- Multiplicative Scatter Correction (MSC)

### Spectral Manipulation
- Spectral resampling
- Band cropping

---

# 2. Analysis Module Architecture Redesign

During implementation it became apparent that the preprocessing hierarchy had become unnecessarily deep.

Instead of creating many small files, the analysis package has been redesigned into a much flatter architecture.

New structure:

```text
analysis/

__init__.py
analyzer.py
statistics.py

decomposition.py
clustering.py
similarity.py
feature_extraction.py
segmentation.py
unmixing.py
```

Advantages:

- easier navigation
- fewer tiny files
- easier maintenance
- better scalability
- cleaner public API

---

# 3. Decomposition Module Implemented

A new file

```text
analysis/decomposition.py
```

was created.

Implemented algorithms:

## Principal Component Analysis (PCA)

Implemented using

```python
sklearn.decomposition.PCA
```

Features:

- configurable number of components
- whitening support
- returns fitted sklearn model
- converts scores back into a HyperspectralCube

Returns

```python
scores_cube, model
```

---

## Non-negative Matrix Factorization (NMF)

Implemented using

```python
sklearn.decomposition.NMF
```

Features:

- NNDSVDA initialization
- configurable solver
- configurable beta divergence
- configurable iterations
- validation of non-negative input

Returns

```python
scores_cube, model
```

---

## Independent Component Analysis (ICA)

Implemented using

```python
sklearn.decomposition.FastICA
```

Features:

- configurable whitening
- configurable algorithm
- configurable tolerance
- configurable iterations

Returns

```python
scores_cube, model
```

---

## Truncated Singular Value Decomposition

Implemented using

```python
sklearn.decomposition.TruncatedSVD
```

Features:

- randomized/arpack solvers
- configurable iterations
- configurable components

Returns

```python
scores_cube, model
```

---

# 4. Internal Helper Functions

Created reusable helper functions for decomposition.

## Cube flattening

```python
_flatten_cube()
```

Converts

```text
(lines, samples, bands)
```

into

```text
(pixels, bands)
```

This helper will later be reused by

- clustering
- machine learning
- similarity calculations
- unmixing

---

# 5. HyperspectralCube Improvements

The cube object was generalized to support arbitrary spectral axes.

Previously every cube assumed

```text
Axis 2 = Wavelength
```

This is no longer true after decomposition.

The cube now supports

```python
spectral_axis_name
```

Examples

```text
Wavelength

Principal Component

NMF Component

Independent Component

SVD Component
```

The helper

```python
_new_from_data()
```

was redesigned to preserve metadata while allowing a new spectral axis to be specified.

This significantly improves the flexibility of the HyperspectralCube class.

---

# 6. API Design Decisions

Several important architectural decisions were finalized.

## Analysis returns cubes whenever possible

Instead of returning only NumPy arrays,

```python
scores_cube, model
```

is now the standard return type.

Advantages:

- output remains compatible with plotting
- preprocessing can be chained
- statistics remain available
- metadata remains attached
- object-oriented workflow

Example

```python
scores_cube, model = cube.analysis.pca()

scores_cube.plot.rgb()
scores_cube.statistics.mean()
```

---

## Consistent decomposition API

All decomposition methods now follow the same interface.

```python
cube.analysis.pca()

cube.analysis.nmf()

cube.analysis.ica()

cube.analysis.truncated_svd()
```

Each returns

```python
scores_cube, fitted_model
```

---

# 7. Testing

Testing became the primary focus after implementation.

## Expanded preprocessing testing

Designed additional tests for

- derivatives
- normalization
- SNV
- MSC
- resampling
- band cropping

The tests verify

- cube immutability
- metadata preservation
- wavelength preservation
- correct shapes
- validation behaviour

---

## Analysis testing

Created

```text
test_analysis.py
```

Initial tests implemented for

- PCA
- NMF
- ICA
- Truncated SVD

Each algorithm is tested for

- returned object types
- spatial shape preservation
- component count
- metadata preservation
- spectral axis name
- original cube unchanged
- invalid parameter handling

---

# 8. Debugging

Several implementation issues were resolved.

### Fixed

- derivative vs derivate naming inconsistency
- missing analyzer methods
- missing imports
- dtype expectations for decomposition results
- immutable cube testing strategy
- NMF negative data validation
- spectral axis handling
- CubeAnalyzer integration

---

# Current Project Status

```text
HyperspectralSpy

IO
✔ Complete

Core
✔ Complete

Visualization
✔ Complete

Statistics
✔ Complete

Preprocessing
✔ Complete (v0.1)

Analysis
├── Statistics ✔
├── Decomposition ✔
├── Clustering
├── Similarity
├── Feature Extraction
├── Segmentation
└── Unmixing
```

---

# Next Session Goals

Priority 1

- Finish all preprocessing tests
- Finish decomposition tests
- Achieve full passing test suite

Priority 2

Begin the next analysis module:

- Similarity metrics

Planned algorithms

- Spectral Angle Mapper (SAM)
- Spectral Information Divergence (SID)
- Euclidean Distance
- Correlation Similarity
- Cosine Similarity

---

# Overall Progress

Today's work represents one of the largest architectural milestones of the project.

Highlights include:

- Completion of the preprocessing module.
- Major redesign of the analysis architecture into a flatter and more maintainable structure.
- Implementation of four classical linear decomposition algorithms.
- Generalization of the HyperspectralCube to support arbitrary spectral axes.
- Establishment of the analysis testing framework.

The project has now transitioned from primarily handling hyperspectral data to performing advanced hyperspectral analysis, marking the beginning of the analytical capabilities of HyperspectralSpy.

# HyperspectralSpy Development Notebook
**Date:** 2026-07-20

---

# Documentation Sprint — Day 1

Today's work focused on establishing the complete documentation infrastructure for HyperspectralSpy. Rather than writing isolated pages, the goal was to design a documentation system that can scale as the project grows while remaining largely synchronized with the source code through automatic API generation.

This marks the transition of HyperspectralSpy from a research codebase toward a polished open-source scientific software project.

---

## Documentation Framework

Selected the documentation stack:

- MkDocs
- Material for MkDocs
- mkdocstrings (Python)
- pymdown-extensions

Reasons:

- Automatic API generation from docstrings
- Modern responsive documentation
- Clean navigation
- Easy maintenance
- Suitable for scientific Python libraries

Installed documentation dependencies and successfully served the documentation locally using:

```bash
mkdocs serve
```

---

## Documentation Philosophy

Established the overall philosophy of the documentation.

The documentation should teach users **how to think in HyperspectralSpy**, rather than simply documenting functions.

Documentation hierarchy:

```
Home

Getting Started

User Guide

Tutorials

API Reference

Developer Guide

Community
```

The API Reference will remain automatically generated from source code, while conceptual explanations live inside the User Guide.

---

## Documentation Structure

Created the overall documentation roadmap.

```
docs/

index.md

installation.md

quickstart.md

user-guide/

api/

tutorials/

images/

faq.md

contributing.md
```

---

## Homepage (`index.md`)

Completed the documentation landing page.

Major sections include:

- Introduction
- Why HyperspectralSpy?
- Design Philosophy
- Typical Workflow
- Features
- Documentation Overview
- Intended Applications
- Project Status
- Citation
- License

A conceptual architecture diagram was planned but intentionally postponed for manual design.

---

## Installation Guide (`installation.md`)

Completed installation instructions covering:

- Python requirements
- Virtual environments
- Installation from PyPI
- Installation from source
- Editable installs
- Development dependencies
- Installation verification
- Troubleshooting
- Next steps

---

## Quick Start Guide (`quickstart.md`)

Created a complete first-use workflow.

Topics include:

- Importing HyperspectralSpy
- Loading data
- Inspecting a cube
- Viewing metadata
- RGB visualization
- Band visualization
- Spectrum plotting
- Basic statistics
- PCA example
- Saving processed data

The Quick Start intentionally introduces the workflow without overwhelming new users with implementation details.

---

## User Guide Design

Designed the conceptual structure of the User Guide.

```
Introduction

The HyperspectralCube

Loading Data

Working with Metadata

Visualization

Preprocessing

Analysis

Statistics

Saving Data

Best Practices
```

The User Guide focuses on concepts rather than API details.

---

## User Guide Introduction

Created the introductory chapter explaining:

- Philosophy of HyperspectralSpy
- Scientific object-oriented workflows
- Why the library revolves around the HyperspectralCube
- Typical analysis workflow

This page serves as the conceptual foundation of the documentation.

---

## The HyperspectralCube Guide

Created one of the most important documentation pages.

Topics include:

- What is a hyperspectral cube?
- Three-dimensional representation
- Loading a cube
- Inspecting cube metadata
- Cube properties
- Working with cube methods
- Why object-oriented design
- Best practices
- Typical workflow
- Summary

This chapter establishes the mental model for the remainder of the documentation.

---

## API Documentation

Successfully enabled automatic API generation using mkdocstrings.

Configured:

- mkdocstrings
- Material theme
- source path
- automatic module documentation

Created API documentation pages for:

- Core
- IO
- Analysis
- Preprocessing
- Statistics
- Visualization

The API now updates automatically whenever docstrings change.

---

## Community Documentation

Created two additional documentation pages.

### Contributing

Includes:

- Development setup
- Editable installation
- Testing
- Code formatting
- Documentation workflow
- Pull request guidelines
- Bug reporting
- Feature requests
- Community guidelines

### FAQ

Covers:

- Supported file formats
- Purpose of HyperspectralCube
- Supported application areas
- Machine learning support
- NumPy interoperability
- Bug reporting
- API documentation
- Project stability
- Documentation contributions

---

## mkdocs.yml

Completely reorganized the documentation navigation.

Final structure:

```
Home

Getting Started

User Guide

API Reference

Community
```

Added:

- navigation tabs
- expandable navigation
- search improvements
- code copy buttons
- automatic API generation
- Markdown extensions

---

## Documentation Strategy Decisions

Several important architectural decisions were finalized.

- API documentation will always be autogenerated.
- User Guide explains concepts, not individual functions.
- Tutorials will provide complete scientific workflows.
- Developer documentation will target contributors.
- Example notebooks will be added after the first stable release.
- Documentation should mirror the scientific workflow rather than package structure.

---

# Current Project Status

Current project areas:

- Core package largely complete
- Test suite largely complete
- Synthetic benchmark dataset complete
- Documentation infrastructure complete
- API generation operational

Remaining work before Version 0.1:

- Complete User Guide
- Complete Tutorials
- Developer Guide
- Example Gallery
- Improve docstrings where necessary
- Final documentation polish
- Package validation
- PyPI preparation

---

# Reflections

Today's work significantly changed the maturity of the project.

Rather than simply documenting code, the documentation now communicates the philosophy behind HyperspectralSpy and establishes a coherent learning path for new users.

The project is beginning to resemble mature scientific Python libraries such as NumPy, scikit-image, xarray, and RamanSPy in terms of documentation structure.

The decision to combine manually written conceptual guides with automatically generated API documentation should minimize maintenance effort while keeping the documentation synchronized with the evolving codebase.

Overall, this was one of the most productive documentation sessions of the project so far.