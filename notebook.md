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