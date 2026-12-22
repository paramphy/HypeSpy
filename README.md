# HyperSpecPy

**HyperSpecPy** is an open-source Python library for working with hyperspectral image
cubes. It provides an object-oriented interface for loading ENVI data, inspecting
wavelength-calibrated cubes, visualising spectra and images, preprocessing data, and
performing scientific analysis.

The package is developed for reproducible scientific workflows, with applications in
materials science, optical spectroscopy, remote sensing, and laboratory hyperspectral
imaging.

> **Project status:** pre-alpha, version 0.1.0. The API is still evolving. Validate
> scientific results against independent measurements and inspect analysis diagnostics
> before drawing physical conclusions.

## What is included

- ENVI data loading (BIL, BSQ and BIP interleaves).
- A `HyperspectralCube` data model using the array convention
  `(lines, samples, bands)`.
- RGB, band, spectrum, map and distribution visualisation.
- Spectral and spatial preprocessing.
- Descriptive statistics and dimensionality reduction (PCA, ICA, NMF and SVD).
- Clustering and spectral similarity methods.
- Spectral derivatives, Tauc-style bandgap fitting and exploratory reflectance-fringe
  thickness estimation.
- Reusable ROI and mask-selection utilities.

Some analysis and visualisation functions depend on optional extras. See
[Installation](#installation) and [Optional dependencies](#optional-dependencies).

## Installation

Python 3.11 or newer is required. A virtual environment is recommended.

### Install the package

If a release is available on PyPI:

```bash
python -m pip install hyperspectralspy
```

To use the current source repository instead:

```bash
git clone https://github.com/paramphy/HyperSpecPy.git
cd HyperSpecPy
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

Install the package in editable mode:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

### Optional dependencies

Install only the extras needed by your workflow:

| Extra | Adds |
|---|---|
| `ml` | scikit-learn and UMAP; PCA, ICA, NMF, SVD and clustering workflows |
| `image` | scikit-image and OpenCV |
| `io` | h5py and tifffile |
| `interactive` | napari and PyQt6 |
| `dev` | pytest, coverage, Ruff, Black, mypy, build and twine |
| `docs` | MkDocs, Material theme, mkdocstrings and Markdown extensions |

For example:

```bash
python -m pip install -e ".[ml]"
python -m pip install -e ".[ml,dev]"
python -m pip install -e ".[all]"
```

The repository test suite uses the ML extra. Install it before running tests.

## Quick start

### 1. Prepare an ENVI dataset

An ENVI dataset normally consists of a header file and its matching binary data file.
For example:

```text
sample.hdr
sample.bil
```

The header and binary file must have matching dimensions and compatible interleave,
data type and byte-order information. Pass either the `.hdr` file or the corresponding
`.bil`, `.bsq` or `.bip` file to the loader.

### 2. Load and inspect the cube

```python
import hyperspectralspy as hs

cube = hs.load("path/to/sample.hdr")

print(cube)
print("Shape (lines, samples, bands):", cube.shape)
print("Wavelength range (nm):", cube.spectral_range)
print("Data type:", cube.dtype)
print("Metadata:", cube.metadata)
```

### 3. Visualise the data

```python
# RGB composite
fig, ax = cube.plot.rgb()

# One spectral band (zero-based band index)
fig, ax = cube.plot.band(50)

# Spectrum at (row, column)
fig, ax = cube.plot.spectrum(100, 150)
```

The plotting methods return Matplotlib figure and axes objects. You can display them
in an interactive Python session or save them:

```python
fig.savefig("spectrum.png", dpi=300, bbox_inches="tight")
```

### 4. Run analysis

```python
# Descriptive statistics
mean_value = cube.statistics.mean()
std_value = cube.statistics.std()

# PCA requires the [ml] extra
pca_cube, pca_model = cube.analysis.pca(n_components=3)
print(pca_model.explained_variance_ratio_)
```

### 5. Preprocess without modifying the original cube

Most preprocessing operations return a new cube:

```python
normalised = cube.preprocess.normalize()
cropped = normalised.preprocess.crop(
    lines=(0, 100),
    samples=(0, 100),
)
```

Check the relevant method documentation for exact parameters and return values.

## Documentation

Start with the [installation guide](docs/installation.md) and [quick start](docs/quickstart.md).
The [user guide](docs/user-guide/introduction.md) covers loading, metadata, visualisation,
preprocessing and analysis. The [API reference](docs/api/core.md) documents package
interfaces. Scientific methods and limitations are described in the dedicated
[bandgap](docs/user-guide/bandgap_analysis.md) and
[thickness mapping](docs/user-guide/thickness_mapping.md) guides.

Build and preview the documentation locally:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```

Then open the local URL printed by MkDocs. To check the build for broken references and
warnings:

```bash
mkdocs build --strict
```

## Repository layout

```text
src/hyperspectralspy/   Installable Python package
tests/                  Unit, integration and scientific tests
examples/               Small examples of the public package API
research/cus_zn/        CuS–ZnS sample-specific research workflows and configuration
docs/                   User and developer documentation
.github/workflows/      Continuous integration and documentation workflows
```

The CuS–ZnS scripts are research applications, not part of the installed package API.
Run them from the repository root as described in
[research/cus_zn/README.md](research/cus_zn/README.md).

## Run the tests

From the repository root, with the development and ML extras installed:

```bash
python -m pip install -e ".[dev,ml]"
pytest
```

Useful focused commands:

```bash
pytest tests/unit
pytest tests/integration
pytest tests/analysis
ruff check src tests
black --check src tests
```

## Scientific use and limitations

Bandgap estimates from reflectance use pseudo-absorbance and should be interpreted as
pseudo-bandgap estimates, not automatically as true absorption-coefficient bandgaps.
The reflectance-fringe thickness method is exploratory and relies on simplifying optical
assumptions. Review the method-specific documentation and diagnostics before using
these outputs quantitatively.

## Contributing

Bug reports, documentation improvements, examples and code contributions are welcome.
Read [CONTRIBUTING](docs/contributing.md) before opening a pull request. Please include
tests for behavioural changes and document scientific assumptions where relevant.

## License

HyperSpecPy is distributed under the MIT License. See [LICENSE](LICENSE).
