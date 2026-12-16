# Exploratory reflectance-fringe thickness mapping

HyperspectralSpy provides an exploratory thickness estimator based on the
spacing of reflectance extrema in inverse wavelength. It fits fringe order
against `1 / wavelength` for maxima and minima separately, compares the two
optical-thickness estimates, and divides by each supplied refractive index.
The default assumptions are `n = 1.5, 2.0, 2.5, 3.0`. The four maps therefore
use the same detected extrema and differ only by the assumed refractive index.

```python
result = cube.analysis.thickness_envelope(
    mask=film_mask,
    wavelength_range_nm=(650, 890),
    refractive_indices=(1.5, 2.0, 2.5, 3.0),
    smoothing_window=7,       # odd number of spectral samples; None disables
    smoothing_polyorder=2,
    prominence=0.03,           # reflectance units; None chooses 5% of robust range
    min_distance_nm=20,
)

thickness_at_n2 = result.thickness_maps_nm[2.0]
valid_pixels = result.valid_mask
confidence = result.confidence_code  # 0 invalid, 1 low, 2 medium, 3 high
```

For an individual pixel, call `estimate_thickness_from_envelope` or inspect
`detect_reflectance_fringes` to obtain extrema and upper/lower envelope arrays:

```python
from hyperspectralspy.analysis import (
    detect_reflectance_fringes,
    estimate_thickness_from_envelope,
)

row, column = 100, 150
fringes = detect_reflectance_fringes(
    cube.wavelengths, cube.spectrum(row, column),
    wavelength_range_nm=(650, 890), smoothing_window=7, prominence=0.03,
)
estimate = estimate_thickness_from_envelope(
    cube.wavelengths, cube.spectrum(row, column),
    wavelength_range_nm=(650, 890), smoothing_window=7, prominence=0.03,
)
fig, ax = cube.plot.fringe_detection(fringes, title=f"ROI pixel ({row}, {column})")
fig.savefig("fringe_diagnostic.png", dpi=200, bbox_inches="tight")
```

The map-level result can be visualised with the existing map plotter, for
example `cube.plot.map(result.thickness_maps_nm[2.0], cbar_label="Thickness (nm)")`.
Validity codes are recorded in `result.validity_code`; the meaning of each code
is included in `result.metadata["validity_codes"]`.

Smoothing affects extrema detection only. NaN/Inf reflectance samples are
ignored, and detection is split at missing spectral samples. The interpolated
envelopes stop at the first and last detected extrema and do not extrapolate.
The map result includes maxima/minima counts, fringe spacing and its robust
spread, fringe-order fit R-squared and residual, maxima/minima disagreement,
quality score, confidence code, and a validity mask. The quality score is a
heuristic; retain the component diagnostics when interpreting a map.

The estimator assumes the detected same-polarity extrema are consecutive. It
does not infer missing fringe orders. Two maxima and two minima permit a
low-confidence estimate, but provide little evidence for a reliable fit.
Pixels with too few extrema or inconsistent spacing are returned as invalid
instead of receiving an extrapolated value. No spatial smoothing is applied.

This is an approximate fringe-spacing method, not a Fresnel or transfer-matrix
fit. It assumes approximately constant refractive index over the selected
spectral interval and sufficiently clear fringes. Absorption, dispersion,
non-normal illumination, substrate effects, roughness, and spectral resolution
can bias the result. Published envelope analyses require multiple clear
maxima/minima and note that absorption reduces fringe visibility; validate the
estimates against an independent thickness measurement where possible
([reflectance-envelope study](https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/sia.7357)).
Do not use the bandgap value as a thickness input.

## CuS-ZnS workflow integration

The standalone CuS-ZnS analysis script can run this stage after bandgap
analysis. Set `THICKNESS_MAPPING_ENABLED = True` near the user settings; it is
`False` by default. The wavelength interval, prominence, smoothing, minimum
peak separation, refractive-index assumptions, and acceptance thresholds are
configurable in the same section.

When enabled, the script writes four `.npy` maps, a shared-scale comparison
figure, fringe-quality maps, a per-pixel CSV with sample coordinates and
validity status, a per-index summary CSV, selected-pixel fringe plots, and a
thickness-versus-index diagnostic under `OUTPUT_ROOT/<sample>/thickness/`.
