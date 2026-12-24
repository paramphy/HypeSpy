# Visualization

Plotting is available through `cube.plot`. Plot methods return Matplotlib figure and
axes objects, so figures can be customised or saved using the normal Matplotlib API.

## RGB composite

Create an RGB composite from selected spectral bands or the default band-selection
behaviour:

```python
fig, ax = cube.plot.rgb()
fig.savefig("rgb_composite.png", dpi=300, bbox_inches="tight")
```

An RGB composite is a visual representation, not a calibrated colour measurement.
Check the selected bands and display scaling when comparing samples.

## Single-band image

Display one band using its zero-based spectral index:

```python
fig, ax = cube.plot.band(50)
fig.savefig("band_050.png", dpi=300, bbox_inches="tight")
```

## Pixel spectrum

Plot the spectrum at a spatial location. Coordinates are given as line (row), then
sample (column):

```python
fig, ax = cube.plot.spectrum(100, 150)
fig.savefig("pixel_spectrum.png", dpi=300, bbox_inches="tight")
```

## Maps and diagnostics

Analysis methods often return two-dimensional maps such as bandgap, fit quality,
cluster labels or thickness. These numerical arrays can be plotted with the map
plotter where supported:

```python
fig, ax = cube.plot.map(
    result.bandgap_eV,
    cbar_label="Bandgap (eV)",
)
```

For specialised diagnostic plots, consult the relevant analysis guide. In particular,
the [bandgap guide](bandgap_analysis.md) describes Tauc-fit diagnostics and the
[thickness guide](thickness_mapping.md) describes fringe-detection plots.

## Saving figures

```python
fig.savefig(
    "figure.png",
    dpi=300,
    bbox_inches="tight",
)
```

Keep the colour scale, units, masks and display limits consistent when preparing
comparative figures.
