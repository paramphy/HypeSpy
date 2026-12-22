# Loading hyperspectral data

HyperSpecPy currently provides an ENVI reader. An ENVI dataset is typically stored as a
header file (`.hdr`) and a binary data file (`.bil`, `.bsq` or `.bip`).

## Load a dataset

Use the top-level loader:

```python
import hyperspectralspy as hs

cube = hs.load("sample.hdr")
```

You can also pass the associated binary file:

```python
cube = hs.load("sample.bil")
```

The reader locates the matching header and binary file. The files must share a base name
and be in the same directory.

## Read with the ENVI reader directly

For more control over the IO layer, use `ENVIReader`:

```python
from hyperspectralspy.io import ENVIReader

reader = ENVIReader("sample.hdr")
cube = reader.read()
```

## Data layout

Loaded data is represented as a three-dimensional NumPy array with the convention
`(lines, samples, bands)`. The wavelength vector contains one wavelength per spectral
band when wavelength information is present in the ENVI header.

```python
print(cube.shape)
print(cube.data.dtype)
print(cube.wavelengths)
print(cube.metadata)
```

## Common loading errors

- **Missing binary file:** check that the matching `.bil`, `.bsq` or `.bip` file is
  beside the header.
- **Dimension mismatch:** verify the ENVI `lines`, `samples`, `bands`, `data type`
  and `header offset` values against the binary file.
- **Unsupported interleave or data type:** check that the header uses a supported ENVI
  interleave (BIL, BSQ or BIP) and data type.

The reader validates the header and binary data size rather than silently reshaping
inconsistent data.
