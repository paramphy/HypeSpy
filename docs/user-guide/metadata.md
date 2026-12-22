# Working with metadata

A `HyperspectralCube` stores the metadata associated with its dataset alongside the
spectral data.

## Inspect metadata

```python
cube = hs.load("sample.hdr")

print(cube.metadata)
print(cube.name)
print(cube.wavelengths)
print(cube.spectral_range)
```

The `metadata` property returns a dictionary copy. For ENVI data, it includes parsed
header attributes and reader fields such as interleave, byte order, header offset,
data type, lines, samples and bands.

## Wavelength calibration

The wavelength array has one entry for each spectral band. The cube uses the
`(lines, samples, bands)` data convention, so the last axis corresponds to wavelengths.

```python
if cube.wavelengths is not None:
    print(cube.wavelengths[0], cube.wavelengths[-1])
    print(cube.spectral_range)
    print(cube.spectral_resolution)
```

The wavelength values are read from the ENVI header. Confirm that the units and
calibration are appropriate for your instrument before performing quantitative analysis.

## Metadata after processing

Preprocessing and analysis operations that create a new cube generally preserve relevant
metadata and the dataset name. A transformation may also change the spectral axis
(for example, PCA component scores are not wavelengths). Check the returned cube's
`spectral_axis_name` and metadata rather than assuming every transformed axis remains
a wavelength axis.
