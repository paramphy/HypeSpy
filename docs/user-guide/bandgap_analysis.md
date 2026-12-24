# Bandgap analysis

HypeSpy provides pixelwise Tauc-style optical bandgap fitting through
`cube.analysis.bandgap()`. It returns a `BandgapResult` containing the fitted
bandgap map, fit-quality maps and diagnostics. The standalone function
`bandgap_from_cube(cube, ...)` provides the same calculation.

> **Important:** reflectance mode uses pseudo-absorbance and returns a
> pseudo-bandgap. It is not automatically equivalent to a bandgap derived from a
> measured absorption coefficient. Treat the output as an optical estimate and
> validate it against independent measurements where possible.

## 1. Physical and numerical basis

Photon energy is calculated from wavelength using

```
E (eV) = 1239.841984 / wavelength (nm)
```

The allowed-transition Tauc ordinate is formed from the selected optical quantity:

- `direct_allowed`: `(alpha * E)^2`
- `indirect_allowed`: `sqrt(alpha * E)`

Here, `alpha` is an absorption coefficient for transmission mode and a
pseudo-absorbance-derived quantity for reflection mode. The fitted linear region is
extrapolated to the energy axis; its intercept gives the fitted `Eg`.

## 2. Reflection and transmission modes

### Reflection

Reflection mode transforms reflectance using `-log10(R)` before the Tauc transform.
It does not calculate a true absorption coefficient. The resulting value should be
reported as a **reflectance-derived pseudo-bandgap**.

```python
result = cube.analysis.bandgap(
    method="reflection",
    transition="direct_allowed",
    fit_range_eV=(2.0, 3.0),
)
```

Ensure reflectance is on a physically meaningful scale and that invalid, saturated or
near-zero values have been handled appropriately before fitting.

### Transmission

Transmission mode uses the Beer–Lambert expression `alpha = -ln(T) / d` and requires
the film thickness:

```python
result = cube.analysis.bandgap(
    method="transmission",
    thickness_nm=92,
    transition="direct_allowed",
    fit_range_eV=(2.0, 3.0),
)
```

The estimate can be biased by substrate/interface reflection, scattering, interference,
nonuniform thickness and departures from the assumptions of Beer–Lambert attenuation.
Use an appropriate optical correction model when those effects are significant.

## 3. Select the initial fit window

The optimiser keeps the fit-window width fixed while shifting its midpoint to improve
the fit. There are two ways to set the starting interval.

### Manual interval

Pass two increasing photon energies in eV:

```python
result = cube.analysis.bandgap(
    method="reflection",
    transition="direct_allowed",
    fit_range_eV=(2.25, 2.75),
)
```

### Automatically detected edge

Set `fit_range_eV=None` (the default). HypeSpy detects the strongest positive slope
in a smoothed Tauc spectrum, then creates a starting interval extending
`edge_window_fraction` of the detected edge energy on either side. The edge search
can be constrained to an energy interval:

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

The detected edge is a starting-window heuristic, not a physical bandgap result.
Inspect the selected fit interval and the corresponding Tauc curve.

## 4. Pixelwise fitting and acceptance

```python
result = cube.analysis.bandgap(
    method="reflection",
    transition="direct_allowed",
    fit_range_eV=(2.0, 3.0),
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

The optimiser independently shifts the fit-window midpoint for each pixel. It seeks a
finite, positive-slope fit with positive `Eg`, then maximises R-squared and uses RMSE
to break ties. Plausible bandgap bounds and the minimum R-squared are final acceptance
criteria; they are not used to steer the search.

If the initial interval has no physically eligible fit, the optimiser scans the allowed
midpoint range to look for a usable interval before refinement. If no valid candidate
is found, the selected bandgap and slope are reported as NaN rather than returning a
negative bandgap as a physical result.

## 5. Result fields and diagnostics

The `BandgapResult` includes:

| Field | Meaning |
|---|---|
| `bandgap_eV` | Selected bandgap estimate in eV; NaN where no physical fit is selected |
| `r_squared` | Coefficient of determination for the selected linear fit |
| `slope`, `intercept` | Linear-fit coefficients |
| `rmse` | Root-mean-square residual of the selected fit |
| `fit_points` | Number of finite points used in the fit |
| `accepted_mask` | Pixels satisfying the configured acceptance criteria |
| `fit_min_eV`, `fit_max_eV` | Selected fit-window boundaries |
| `midpoint_eV`, `midpoint_shift_eV` | Selected window midpoint and its shift from the initial midpoint |
| `energy_eV` | Photon-energy axis |
| `tauc_cube` | Tauc-transformed spectral data |
| `metadata` | Method, transition and fit-window configuration/diagnostics |

The ROI-level spectrum optimiser also records the tested candidate windows and local
stability information. A finite local bandgap span can coexist with a rejected best fit;
it is a diagnostic and does not override `best_fit_accepted`.

## 6. Inspect the maps and representative spectra

```python
fig, ax = cube.plot.map(
    result.bandgap_eV,
    cbar_label="Pseudo-bandgap (eV)",
)
fig.savefig("bandgap_map.png", dpi=300, bbox_inches="tight")

fig, ax = cube.plot.map(
    result.r_squared,
    cbar_label="R-squared",
)
fig.savefig("bandgap_r_squared.png", dpi=300, bbox_inches="tight")

fig, ax = cube.plot.map(
    result.accepted_mask.astype(float),
    cbar_label="Accepted pixel (1 = yes)",
)
fig.savefig("bandgap_acceptance.png", dpi=300, bbox_inches="tight")
```

Also inspect representative spectra and their selected Tauc fit windows. A high
R-squared alone does not establish that the fitted interval represents a physically
meaningful absorption edge. Check spatial patterns, fit-point counts, residuals and
whether the fitted interval is appropriate across compositionally different regions.

## 7. CuS–ZnS workflow integration

The repository's standalone CuS–ZnS script supports two initial-window modes. Set
`TAUC_FIT_RANGE_MODE` to `"auto_edge"` or `"manual"` in
`research/cus_zn/cus_zn_analysis_hypespy_only.py`.

- Automatic mode detects a starting edge from the film-wide mean pseudo-absorbance and
  shares the resolved initial interval between ROI fits and the pixelwise map.
- Manual mode uses `TAUC_MANUAL_FIT_RANGE_EV` as the shared initial interval.

Each ROI or pixel then optimises its own window midpoint against its own spectrum. The
chosen mode and resolved interval are recorded in the workflow settings and summaries.
For a single ROI spectrum, `optimize_tauc_spectrum()` accepts
`initial_fit_range_eV=(low, high)` for manual mode or `None` for edge-centred mode.

## 8. Limitations and reporting recommendations

- Reflection mode is pseudo-absorbance based; label its output as a pseudo-bandgap.
- Transmission mode depends on film thickness and Beer–Lambert assumptions.
- No smoothing is applied to the spectra used in the linear regression itself.
- Edge detection uses a smoothed Tauc spectrum only to select an initial interval.
- The automatically detected edge may yield a starting interval partly outside the
  measured energy range; only measured finite points are fitted.
- Different transitions and fit windows can produce different estimates. Report the
  transition model and fitting interval.
- A high R-squared is not proof of a correct physical model.
- Compare with independent optical or structural measurements where possible.

For reproducible reporting, include the measurement mode, transition, thickness where
applicable, wavelength/energy range, fit-window mode, acceptance criteria and diagnostic
maps alongside the numerical bandgap result.
