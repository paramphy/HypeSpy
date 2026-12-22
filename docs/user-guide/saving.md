# Saving data

The cube exposes a `save()` method for exporting data. The available output options
depend on the installed version and supported writer implementations. Check the method
signature in your installed version before relying on a particular file format.

## Save a processed cube

```python
processed = cube.preprocess.normalize()
processed.save("results/normalised_cube")
```

Use a descriptive output path and keep the original source data unchanged. For
reproducibility, also save the analysis parameters and any masks or calibration values
used by your workflow.

## Save numerical results and figures

Analysis methods may return NumPy arrays or result objects. These can be exported with
standard Python tools:

```python
import numpy as np

np.save("results/bandgap_map.npy", result.bandgap_eV)
fig.savefig("results/bandgap_map.png", dpi=300, bbox_inches="tight")
```

For tables, use pandas or the Python CSV module. Keep units and processing settings with
the exported result so the data can be interpreted later.
