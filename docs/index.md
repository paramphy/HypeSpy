# HyperSpecPy documentation

HyperSpecPy is a Python library for loading and analysing hyperspectral image cubes.
The core data convention is `(lines, samples, bands)`, with wavelength calibration
associated with the final spectral axis.

## Start here

1. [Install HyperSpecPy](installation.md).
2. Follow the [quick start](quickstart.md) to load an ENVI dataset and inspect it.
3. Read the [user guide](user-guide/introduction.md) for detailed workflows.
4. Browse the [API reference](api/core.md) for classes and functions.

## Current capabilities

- ENVI hyperspectral data loading (BIL, BSQ and BIP).
- Cube inspection, metadata access and visualisation.
- Spectral and spatial preprocessing.
- Statistics, dimensionality reduction and clustering.
- Spectral derivatives and similarity analysis.
- Tauc-style optical bandgap fitting.
- Exploratory reflectance-fringe thickness estimation.

Machine-learning methods require the `ml` optional dependency group. See
[installation](installation.md) for all extras.

## Scientific guides

The [bandgap guide](user-guide/bandgap_analysis.md) explains fit-window selection,
acceptance criteria and interpretation. The [thickness mapping guide](user-guide/thickness_mapping.md)
describes the fringe-spacing assumptions and diagnostics.

## Project status

The package is pre-alpha and under active development. APIs and analysis options may
change. Scientific outputs should be checked against diagnostics and, where possible,
independent measurements.

## Development

See the [architecture guide](architecture.md) and
[contribution instructions](contributing.md) for information about the codebase,
tests and documentation workflow.
