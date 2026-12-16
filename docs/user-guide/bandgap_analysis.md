# Bandgap analysis

`HyperspectralCube.analysis.bandgap()` performs pixelwise Tauc-style fitting and returns a `BandgapResult` containing the bandgap map, R-squared, slope and intercept, RMSE, fit-point count, acceptance mask, and optimised fit-window maps. The package-level equivalent is `bandgap_from_cube(cube, ...)`.

## Select a fit-window method

The optimiser keeps the fit-window width fixed while it shifts the midpoint to maximise R-squared. Choose its starting interval in either of two ways:

- **Manual interval:** pass two increasing photon energies in eV, such as `fit_range_eV=(2.25, 2.75)`. This keeps the previous fixed-range workflow.
- **Detected-edge interval:** pass `fit_range_eV=None` (the package default). HyperspectralSpy detects the strongest positive slope in a smoothed Tauc spectrum, then starts with an interval extending 30% of the detected edge energy on either side. Set `edge_window_fraction` to change the fraction and `edge_search_range_eV=(low, high)` to constrain the edge search.

Detected-edge example:

```python
result = cube.analysis.bandgap(
    method="reflection",
    transition="direct_allowed",
    fit_range_eV=None,
    edge_window_fraction=0.30,
    edge_search_range_eV=(1.5, 3.3),
)
print(result.metadata["detected_edge_eV"])
print(result.metadata["fit_range_eV"])
```

Manual example:

```python
result = cube.analysis.bandgap(
    method="reflection",
    transition="direct_allowed",
    fit_range_eV=(2.25, 2.75),
)
```

For the standalone CuS-ZnS workflow, set `TAUC_FIT_RANGE_MODE` near the top of `cus_zn_analysis_hyperspectralspy_only.py` to `"auto_edge"` or `"manual"`. Automatic mode detects one starting edge from the film-wide mean pseudo-absorbance and shares its initial fit range between the ROI fits and pixelwise map. Manual mode shares `TAUC_MANUAL_FIT_RANGE_EV` between them. Each ROI or pixel then optimises its own window midpoint against its own spectrum. The selected mode and resolved shared range are recorded in the analysis settings and summaries.

For a single ROI spectrum, `optimize_tauc_spectrum()` uses the corresponding `initial_fit_range_eV` argument: pass `(low, high)` for manual mode or `None` for edge-centred mode. It detects and reports an edge for diagnostics in both modes, but the detected edge only determines the initial interval when no manual range is supplied.

## Pixelwise analysis example

```python
result = cube.analysis.bandgap(
    method="reflection",                 # or "transmission"
    transition="direct_allowed",        # or "indirect_allowed"
    fit_range_eV=(2.0, 3.0),             # explicit manual interval; None uses edge-centred
    max_midpoint_shift_eV=0.20,
    midpoint_step_eV=0.05,
    min_step_eV=0.0125,
    min_points=6,
    bandgap_bounds_eV=(0.5, 3.5),
    minimum_r_squared=0.90,
)

bandgap_map = result.bandgap_eV
r_squared_map = result.r_squared
accepted_pixels = result.accepted_mask
```

For transmission, supply `thickness_nm`:

```python
result = cube.analysis.bandgap(
    method="transmission",
    thickness_nm=92,
    transition="direct_allowed",
    fit_range_eV=(2.0, 3.0),
)
```

If the initial window produces an invalid fit, the optimiser scans the allowed midpoint range at the coarser of the configured initial and minimum steps, looking for a finite, positive-slope fit with Eg above zero. It then resumes midpoint refinement there. If no such window exists, the selected Eg and slope are reported as NaN instead of returning negative values as bandgap results.

The ROI `local_bandgap_span_eV` measures the spread among nearby finite, positive-slope fits. It is reported independently of the configured plausible-Eg bounds: a span can be finite even when `best_fit_accepted` is false because the fitted Eg is outside those bounds. A NaN span means fewer than two qualifying nearby fits were available.

## Interpretation

- Reflection uses `-log10(R)` as a pseudo-absorbance. Its Tauc result is a **pseudo-bandgap**, not a true absorption-coefficient bandgap.
- Transmission uses Beer-Lambert `alpha = -ln(T)/d` and requires film thickness. It is an optical estimate; substrate/interface reflection and scattering corrections may be needed.
- In detected-edge mode, the starting interval is based on the strongest positive gradient inside the optional edge-search range. It may extend outside the measured energy range; fits use only measured finite points inside the interval.
- The optimiser keeps the interval width fixed and independently shifts its midpoint for each ROI or pixel. It prefers positive-slope, positive-Eg fits, then maximises R-squared and uses RMSE to break ties. Plausible-Eg bounds and the minimum R-squared remain final acceptance criteria.
- Negative slopes and nonpositive Eg values can appear in the tested-window diagnostics only as invalid trials; selected fit outputs report NaN for them. The initial midpoint step should be larger than or equal to the minimum step to allow multiple refinement scales.
- No smoothing is applied to the spectra used in regression.
- A high R-squared alone does not establish that the fitted region is a physically meaningful absorption edge. Inspect representative Tauc curves and fit-window maps before interpreting results.

The module returns arrays only; it does not perform file export or plotting. Those remain application-level responsibilities.
