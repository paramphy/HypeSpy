# Welcome to HyperspectralSpy

**HyperspectralSpy** is a modern, open-source Python library for hyperspectral image analysis. It provides a clean, object-oriented framework for loading, visualizing, preprocessing, analyzing, and interpreting hyperspectral datasets while promoting reproducible scientific research.

The library is designed to make hyperspectral data analysis intuitive without sacrificing scientific rigor. Whether you are exploring a small laboratory dataset or developing automated analysis pipelines, HyperspectralSpy provides a consistent workflow that allows you to focus on your science rather than data management.

---

## Why HyperspectralSpy?

Hyperspectral imaging has become an essential characterization technique across a wide range of scientific disciplines. Modern instruments can acquire hundreds of spectral bands for every pixel, producing rich multidimensional datasets that reveal chemical composition, material properties, and spatial variation.

Despite the increasing availability of hyperspectral imaging systems, there are relatively few Python libraries specifically designed for scientific hyperspectral analysis with an emphasis on usability, reproducibility, and extensibility.

HyperspectralSpy was created to address this need by providing a unified framework that combines data management, visualization, preprocessing, statistical analysis, dimensionality reduction, and machine learning into a single, coherent interface.

---

## Design Philosophy

HyperspectralSpy is built around several core principles.

### Object-Oriented by Design

A hyperspectral dataset is represented by a single `HyperspectralCube` object. Data, metadata, visualization, preprocessing, analysis, and statistics are all accessed through this object, providing a consistent and discoverable workflow.

### Reproducible Scientific Workflows

Scientific software should encourage reproducibility. HyperspectralSpy aims to provide deterministic, well-documented operations that integrate naturally into research workflows.

### Built for Scientists

The library is designed for researchers rather than software engineers. The API emphasizes readability and simplicity while exposing the flexibility required for advanced analysis.

### Extensible Architecture

The framework is modular and designed to grow with the community. New algorithms, preprocessing methods, file formats, and visualization tools can be integrated without changing the overall user experience.

---

## Typical Workflow

Most analyses follow the same general workflow.

```text
Load Data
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
Interpret Results
    │
    ▼
Export or Save
```

This workflow is reflected throughout the library and the documentation.

---

## Features

Current capabilities include:

- Support for ENVI hyperspectral datasets
- Object-oriented `HyperspectralCube`
- Interactive visualization tools
- RGB and false-color image generation
- Spectral preprocessing methods
- Statistical analysis
- Principal Component Analysis (PCA)
- Independent Component Analysis (ICA)
- Non-negative Matrix Factorization (NMF)
- Classical clustering algorithms
- Publication-quality plotting
- Comprehensive testing framework
- Synthetic benchmark dataset for algorithm validation

Additional features and file formats are planned for future releases.

---

## Documentation Overview

The documentation is organized into several sections.

| Section | Description |
|----------|-------------|
| **Installation** | Install HyperspectralSpy and its dependencies |
| **Quick Start** | Load your first hyperspectral cube in a few minutes |
| **User Guide** | Learn the core concepts and workflows |
| **Tutorials** | Step-by-step examples using real datasets |
| **API Reference** | Automatically generated documentation for every public class and function |
| **Developer Guide** | Architecture, testing, and contribution guidelines |

---

## Intended Applications

Although HyperspectralSpy is designed as a general-purpose hyperspectral analysis framework, it is particularly well suited for laboratory-based scientific imaging, including:

- Materials science
- Semiconductor characterization
- Combinatorial materials discovery
- Optical spectroscopy
- Biomedical imaging
- Agriculture
- Food quality assessment
- Environmental monitoring
- Machine learning for hyperspectral data
- Automated experimentation and self-driving laboratories

---

## Project Status

HyperspectralSpy is currently under active development.

The project already includes the core functionality required for hyperspectral image analysis, while additional algorithms, file formats, and visualization capabilities continue to be added.

Community feedback and contributions are warmly welcomed.

---

## Getting Started

If this is your first time using HyperspectralSpy, we recommend following the documentation in the following order:

1. Installation
2. Quick Start
3. User Guide
4. Tutorials
5. API Reference

This progression introduces the core concepts before moving on to advanced functionality.

---

## Citation

If HyperspectralSpy contributes to your research, please consider citing the project. Citation information will be provided following the first public release.

---

## License

HyperspectralSpy is released under the MIT License.