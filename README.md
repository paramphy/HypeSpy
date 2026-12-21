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

**Development Status:** Pre-Alpha (v0.1.0)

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

The exploratory reflectance-fringe thickness estimator is described in the
[thickness mapping guide](docs/user-guide/thickness_mapping.md).

## Manual film masks

`hyperspectralspy.utils.select_roi_mask` opens a Matplotlib window on an RGB
image. Choose Circle, Rectangle, or Freeform, then drag over the pixels to
include. Multiple shapes are combined. Undo removes the last shape; Reset
clears the selection; Save ROI stores a reusable `.npz` mask; Load saved
displays an existing mask for review; Use ROI accepts the displayed mask.
Set `force_new=True` to disable loading a saved mask. The mask is checked
against the RGB image dimensions before it can be reused.

```python
from hyperspectralspy.utils import select_roi_mask

selection = select_roi_mask(
    rgb_image,
    save_path="results/film_roi_mask.npz",
    force_new=False,
    source_id="sample.hdr",
)
film_mask = selection.mask
```

The selector requires an interactive Matplotlib backend (for example Qt or
Tk). In the CuS-ZnS workflow, set `FILM_MASK_MODE = "manual"` to use it;
`FORCE_NEW_ROI = True` requires a new drawing. The selected mask centroid is
the default origin for physical-coordinate ROIs.

---

## Contributing

Contributions, bug reports, feature requests, and feedback are welcome. If you're interested in improving HyperspectralSpy, please open an issue or submit a pull request.

---

## License

This project is licensed under the MIT License.

## Research workflows

Research-specific applications are maintained separately from the installable package. The CuS–ZnS combinatorial thin-film workflows and sample configuration are in [`research/cus_zn/`](research/cus_zn/). General package examples are in [`examples/`](examples/).
