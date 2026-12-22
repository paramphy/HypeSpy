# Best practices for scientific workflows

## Preserve the raw data

Keep the original instrument files unchanged. Work on new cube objects returned by
preprocessing methods and retain a copy of the source header and acquisition metadata.

## Verify calibration and scaling

Before interpreting spectra, confirm wavelength units, reflectance or radiance scaling,
bad-band ranges and instrument calibration. HyperSpecPy does not infer all instrument-
specific calibration steps automatically.

## Check array conventions

The cube uses `(lines, samples, bands)`; spectral operations act along the final axis.
When exchanging arrays with other packages, verify the expected axis order explicitly.

## Keep spatial masks and ROIs reproducible

Save ROI masks and record their coordinate system, image orientation and source dataset.
If a cube is rotated or cropped, ensure that masks and physical coordinates receive the
same transformation.

## Record analysis parameters

Store wavelength ranges, smoothing settings, fit intervals, refractive-index assumptions,
thresholds, random seeds and package versions alongside exported results.

## Inspect diagnostics

Do not rely on a single scalar metric. For clustering, inspect maps and cluster spectra.
For bandgap analysis, inspect representative Tauc curves, fit windows and acceptance
maps. For thickness estimates, inspect detected extrema, fit quality and validity codes.

## Validate physical interpretation

A good numerical fit does not guarantee a physically valid model. Reflectance Tauc
analysis is a pseudo-bandgap estimate, and the fringe-spacing thickness method uses
simplifying assumptions. Compare results with independent measurements where possible.

## Make workflows repeatable

Use version-controlled scripts and configuration files. Avoid hard-coded paths where
possible, and write results to a dedicated output directory with a record of the input
dataset and configuration.
