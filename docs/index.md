# HypeSpy documentation

HypeSpy is a Python library for loading, visualising, preprocessing and analysing
hyperspectral image cubes. Its central data convention is `(lines, samples, bands)`,
with wavelength calibration associated with the final spectral axis.

## Start here

1. [Install HypeSpy](installation.md).
2. Follow the [quick start](quickstart.md) to load an ENVI dataset.
3. Read the [user guide](user-guide/introduction.md) for detailed workflows.
4. Browse the [API reference](api/core.md) for classes and functions.

## Capabilities

- ENVI hyperspectral data loading (BIL, BSQ and BIP).
- Cube inspection, metadata access and visualisation.
- Spectral and spatial preprocessing.
- Descriptive statistics and dimensionality reduction.
- Clustering, spectral derivatives and spectral similarity.
- Pixelwise Tauc-style optical bandgap fitting.
- Exploratory reflectance-fringe thickness estimation.

Machine-learning, image-processing, interactive-visualisation and additional IO
dependencies are optional. See [installation](installation.md) for the available extras.

## Scientific guides

- [Bandgap analysis](user-guide/bandgap_analysis.md): Tauc transforms, reflection and
  transmission modes, fit-window selection, pixelwise optimisation and diagnostics.
- [Thickness mapping](user-guide/thickness_mapping.md): reflectance-fringe assumptions,
  extrema detection and confidence/validity diagnostics.
- [Best practices](user-guide/best-practices.md): calibration, masks, reproducibility
  and physical interpretation.

## Project status

HypeSpy is an early-stage scientific Python package. The API and analysis options may
change before a stable release. Inspect diagnostics and validate scientific outputs
against independent measurements where possible.

## Development

See the [architecture guide](architecture.md) and
[contribution instructions](contributing.md) for information about the codebase,
tests and documentation workflow.
