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