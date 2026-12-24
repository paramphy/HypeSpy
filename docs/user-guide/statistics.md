# Statistics

HypeSpy exposes descriptive statistics through both the cube's NumPy-like methods and
the `cube.statistics` interface.

## Basic statistics

```python
mean = cube.statistics.mean()
std = cube.statistics.std()
minimum = cube.statistics.min()
maximum = cube.statistics.max()
median = cube.statistics.median()
```

The statistics are computed over the cube unless an operation explicitly accepts an
axis or region. For a hyperspectral cube, the result may be a scalar or an array
depending on the method and requested reduction.

## Percentiles

Percentiles are useful for robust summaries and display-range selection:

```python
p05 = cube.statistics.percentile(5)
p95 = cube.statistics.percentile(95)
```

## Spatial and spectral interpretation

Be explicit about which dimension is being summarised. The data convention is
`(lines, samples, bands)`:

- axis 0 corresponds to image lines;
- axis 1 corresponds to image samples;
- axis 2 corresponds to spectral bands.

When computing statistics on a NumPy array directly, choose the axis deliberately.
Do not confuse a per-band spatial statistic with a per-pixel spectral statistic.

## Masked regions

For region-specific summaries, extract the region or apply a spatial mask before
computing statistics. Retain the mask and coordinate convention with the reported
values so the selected population can be reconstructed.
