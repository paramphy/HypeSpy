# HyperspectralSpy

<center>
<img src="logo.png" alt="drawing" width="200">
</center>

*A modern Python library for hyperspectral image analysis, preprocessing, visualization, and machine learning.*

HyperspectralSpy is an open-source Python package designed to simplify the analysis of hyperspectral imaging data through an intuitive, object-oriented interface. It provides a consistent workflow for loading, visualizing, preprocessing, analyzing, and interpreting hyperspectral datasets while promoting reproducible scientific research.

The project is developed with a strong emphasis on readability, modularity, and extensibility, making it suitable for both exploratory data analysis and automated scientific workflows.

---

## Why HyperspectralSpy?

Hyperspectral imaging is used across many research fields including materials science, remote sensing, biomedical imaging, agriculture, food science, and environmental monitoring. Despite the growing availability of hyperspectral instruments, there is still a lack of lightweight, user-friendly Python libraries that provide a unified workflow from data loading to advanced analysis.

HyperspectralSpy aims to bridge that gap by providing a modern Python API built specifically for hyperspectral data analysis.

---

## Features
<center>
<img src="diagram.png" alt="drawing" width="400">
</center>

Current features include:

- ENVI hyperspectral data support
- Object-oriented data model
- Spectral preprocessing
- Statistical analysis
- Principal Component Analysis (PCA)
- Independent Component Analysis (ICA)
- Non-negative Matrix Factorization (NMF)
- Clustering algorithms
- Interactive visualization tools
- Publication-ready plotting
- Pixelwise and ROI Tauc-style optical bandgap fitting with manual or detected-edge fit windows
- Extensible architecture for future algorithms

---

## Current Status

**Development Status:** Pre-Alpha (v0.0.1)

The project is under active development. Core functionality is available, but the API may change before the first stable release.

---

## Installation

```bash
pip install hyperspectralspy
```

---

## Quick Example

```python
import hyperspectralspy as hs

cube = hs.load("example.hdr")

cube.plot.rgb()

cube.statistics.mean()

scores, model = cube.analysis.pca()

scores.plot.rgb()
```

---

## Documentation

Bandgap fitting options and interpretation are described in the
[bandgap analysis guide](docs/user-guide/bandgap_analysis.md), including fixed
fit intervals and intervals derived from a detected Tauc edge.

---

## Contributing

Contributions, bug reports, feature requests, and feedback are welcome. If you're interested in improving HyperspectralSpy, please open an issue or submit a pull request.

---

## License

This project is licensed under the MIT License.
