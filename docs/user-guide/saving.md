# Saving data and analysis results

Analysis methods return NumPy arrays or result objects. Save the numerical arrays and
the metadata needed to interpret them using standard Python tools.

## Save a processed cube

The underlying cube data can be exported with NumPy:

```python
import numpy as np

np.save("processed_data.npy", processed.data)
if processed.wavelengths is not None:
    np.save("wavelengths_nm.npy", processed.wavelengths)
```

Keep the source ENVI header and binary data with the exported arrays when those files
are needed to reconstruct the original acquisition context. Record any preprocessing
parameters separately.

## Save bandgap results

```python
import numpy as np

np.savez_compressed(
    "bandgap_results.npz",
    bandgap_eV=result.bandgap_eV,
    r_squared=result.r_squared,
    slope=result.slope,
    intercept=result.intercept,
    rmse=result.rmse,
    fit_points=result.fit_points,
    accepted_mask=result.accepted_mask,
    fit_min_eV=result.fit_min_eV,
    fit_max_eV=result.fit_max_eV,
)
```

Store `result.metadata` in a JSON or YAML sidecar after converting any NumPy scalar
values to native Python types.

## Save figures

Plot methods return Matplotlib figures:

```python
fig, ax = cube.plot.band(50)
fig.savefig("band_050.png", dpi=300, bbox_inches="tight")
```

## Reproducibility checklist

For each exported result, retain:

- source dataset identifier and file names;
- HypeSpy, Python and dependency versions;
- wavelength calibration and units;
- preprocessing parameters;
- masks and ROI coordinates;
- analysis mode, fit range and thresholds;
- units, interpretation and known limitations.
