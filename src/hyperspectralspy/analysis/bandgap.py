"""Tauc-style optical bandgap analysis for hyperspectral datacubes.

Reflection mode reports a *pseudo*-bandgap based on -log10(R); it is not a
true absorption coefficient. Transmission mode uses Beer--Lambert
alpha=-ln(T)/d and therefore requires film thickness.

The midpoint optimiser keeps the fit-window width fixed and independently
moves each ROI/pixel window to maximise RÂ². Eg plausibility is applied only
after optimisation, never as a search objective.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

HC_EV_NM = 1239.841984


@dataclass
class BandgapResult:
    """Numerical outputs from pixelwise Tauc analysis."""
    bandgap_eV: np.ndarray
    r_squared: np.ndarray
    slope: np.ndarray
    intercept: np.ndarray
    rmse: np.ndarray
    fit_points: np.ndarray
    accepted_mask: np.ndarray
    fit_min_eV: np.ndarray
    fit_max_eV: np.ndarray
    midpoint_eV: np.ndarray
    midpoint_shift_eV: np.ndarray
    energy_eV: np.ndarray
    tauc_cube: np.ndarray
    method: str
    transition: str
    metadata: dict[str, Any]


def tauc_transform(energy_eV, quantity, transition="direct_allowed"):
    """Calculate the allowed direct or indirect Tauc ordinate."""
    energy = np.asarray(energy_eV, dtype=float)
    q = np.asarray(quantity, dtype=float)
    z = q * energy
    out = np.full(np.broadcast_shapes(z.shape), np.nan, dtype=float)
    valid = np.isfinite(z) & (z > 0)
    if transition == "direct_allowed":
        out[valid] = z[valid] ** 2
    elif transition == "indirect_allowed":
        out[valid] = np.sqrt(z[valid])
    else:
        raise ValueError("transition must be 'direct_allowed' or 'indirect_allowed'")
    return out


def detect_tauc_edge(energy_eV, quantity, transition="direct_allowed",
                     search_range_eV=None):
    """Detect the strongest positive slope in a smoothed Tauc spectrum."""
    energy = np.asarray(energy_eV, dtype=float)
    ordinate = tauc_transform(energy, quantity, transition)
    valid = np.isfinite(energy) & np.isfinite(ordinate)
    if search_range_eV is not None:
        lo, hi = map(float, search_range_eV)
        valid &= (energy >= lo) & (energy <= hi)
    x, y = energy[valid], ordinate[valid]
    if x.size < 5:
        raise ValueError("At least five finite Tauc points are required to detect an edge.")
    window = min(9, x.size if x.size % 2 else x.size-1)
    if window >= 5:
        y_smooth = savgol_filter(y, window_length=window, polyorder=2)
    else:
        y_smooth = y
    gradient = np.gradient(y_smooth, x)
    if gradient.size > 4:
        gradient[:2] = -np.inf
        gradient[-2:] = -np.inf
    edge_index = int(np.argmax(gradient))
    if not np.isfinite(gradient[edge_index]) or gradient[edge_index] <= 0:
        raise ValueError("No positive Tauc edge slope was detected.")
    return float(x[edge_index])


def edge_centered_fit_range(edge_eV, fraction=0.30):
    """Return a range extending ``fraction`` of edge energy on either side."""
    edge = float(edge_eV)
    fraction = float(fraction)
    if not np.isfinite(edge) or edge <= 0 or not 0 < fraction < 1:
        raise ValueError("edge_eV must be positive and fraction must lie between 0 and 1.")
    return edge*(1-fraction), edge*(1+fraction)


def _fit_group(y, x, min_points):
    """Vectorised least-squares fits for rows of spectra."""
    finite = np.isfinite(y)
    n = finite.sum(axis=1).astype(np.int32)
    xx = np.broadcast_to(x, y.shape)
    sx = np.where(finite, xx, 0).sum(axis=1)
    sy = np.where(finite, y, 0).sum(axis=1)
    sxx = np.where(finite, xx * xx, 0).sum(axis=1)
    sxy = np.where(finite, xx * y, 0).sum(axis=1)
    den = n * sxx - sx * sx
    slope = np.divide(n*sxy-sx*sy, den, out=np.full(len(y), np.nan), where=(n >= min_points)&(den > 0))
    intercept = np.divide(sy-slope*sx, n, out=np.full(len(y), np.nan), where=n > 0)
    pred = slope[:, None] * xx + intercept[:, None]
    mean = np.divide(sy, n, out=np.full(len(y), np.nan), where=n > 0)
    ss_res = np.where(finite, (y-pred)**2, 0).sum(axis=1)
    ss_tot = np.where(finite, (y-mean[:, None])**2, 0).sum(axis=1)
    r2 = 1 - np.divide(ss_res, ss_tot, out=np.full(len(y), np.nan), where=ss_tot > 0)
    rmse = np.sqrt(np.divide(ss_res, n, out=np.full(len(y), np.nan), where=n > 0))
    eg = np.divide(-intercept, slope, out=np.full(len(y), np.nan), where=np.isfinite(slope)&(slope != 0))
    return slope, intercept, r2, rmse, eg, n


def _tauc_spectrum_fit(energy, quantity, transition, fit_range, min_points,
                       bandgap_bounds):
    y = tauc_transform(energy, quantity, transition)
    lo, hi = map(float, fit_range)
    use = np.isfinite(energy) & np.isfinite(y) & (energy >= lo) & (energy <= hi)
    xfit, yfit = np.asarray(energy)[use], y[use]
    result = {"fit_min_eV": lo, "fit_max_eV": hi, "n_points": int(xfit.size),
              "slope": np.nan, "intercept": np.nan, "r_squared": np.nan,
              "rmse": np.nan, "bandgap_eV": np.nan, "adjusted_r_squared": np.nan,
              "huber_rmse": np.nan, "residual_trend": np.nan,
              "accepted": False, "search_eligible": False,
              "physical_fit": False}
    if xfit.size < int(min_points):
        return result
    slope, intercept = np.polyfit(xfit, yfit, 1)
    residual = yfit-(slope*xfit+intercept)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((yfit-np.mean(yfit))**2))
    r2 = 1.0-ss_res/ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(np.mean(residual**2)))
    eg = float(-intercept/slope) if slope != 0 else np.nan
    n = int(xfit.size)
    adjusted = 1-(1-r2)*(n-1)/(n-2) if np.isfinite(r2) and n > 2 else np.nan
    scale = 1.4826*np.median(np.abs(residual-np.median(residual)))
    if not np.isfinite(scale) or scale <= 1e-12:
        huber_rmse = rmse
    else:
        delta = 1.345*scale
        absolute = np.abs(residual)
        loss = np.where(absolute <= delta, residual**2,
                        2*delta*absolute-delta**2)
        huber_rmse = float(np.sqrt(np.mean(loss)))
    residual_trend = float(np.polyfit(xfit, residual, 1)[0]) if n >= 3 else np.nan
    eg_lo, eg_hi = map(float, bandgap_bounds)
    result.update({"slope": float(slope), "intercept": float(intercept),
                   "r_squared": float(r2), "rmse": rmse, "bandgap_eV": eg,
                   "adjusted_r_squared": float(adjusted), "huber_rmse": huber_rmse,
                   "residual_trend": residual_trend,
                   "search_eligible": bool(np.isfinite(r2) and np.isfinite(rmse)),
                   "physical_fit": bool(np.isfinite(slope) and slope > 0
                                        and np.isfinite(eg) and eg > 0),
                   "accepted": bool(np.isfinite(r2) and slope > 0 and np.isfinite(eg)
                                    and eg > 0 and eg_lo <= eg <= eg_hi
                                    and np.isfinite(rmse))})
    return result


def _reported_tauc_fit(stats):
    """Hide non-physical Eg and slope values from selected-fit outputs."""
    reported = dict(stats)
    if not reported.get("physical_fit", False):
        reported["slope"] = np.nan
        reported["bandgap_eV"] = np.nan
    return reported


def _fit_candidate_improves(candidate, current):
    """Prefer a finite Eg when the current fit does not have one.

    Once Eg is finite, keep the search on finite-Eg candidates and maximise
    R-squared there. If neither fit has a finite Eg, continue using R-squared
    so a later midpoint can still reach a usable interval.
    """
    candidate_physical = candidate["physical_fit"]
    current_physical = current["physical_fit"]
    if candidate_physical != current_physical:
        return candidate_physical
    candidate_r2, current_r2 = candidate["r_squared"], current["r_squared"]
    if not np.isfinite(current_r2):
        return bool(np.isfinite(candidate_r2))
    if not np.isfinite(candidate_r2):
        return False
    if candidate_r2 > current_r2+1e-10:
        return True
    tied = abs(candidate_r2-current_r2) <= 1e-10
    return bool(tied and np.isfinite(candidate["rmse"])
                and candidate["rmse"] < current["rmse"]-1e-12)


def optimize_tauc_spectrum(energy_eV, quantity, *, transition="direct_allowed",
                           initial_fit_range_eV=None,
                           edge_window_fraction=0.30,
                           maximum_midpoint_shift_eV=0.20,
                           midpoint_step_eV=0.05, minimum_step_eV=0.0125,
                           minimum_points=6, bandgap_bounds_eV=(0.5, 3.5),
                           minimum_r_squared=0.90,
                           edge_search_range_eV=None,
                           stability_tolerance_eV=0.12):
    """Refine one ROI's fixed-width Tauc fit interval by increasing R-squared.

    Eg limits and minimum R-squared are acceptance criteria only; they do not
    steer the midpoint search. A non-finite Eg triggers continued search:
    finite-Eg candidates take priority, then R-squared is maximised. The result
    includes every tested candidate.
    """
    energy = np.asarray(energy_eV, dtype=float)
    quantity = np.asarray(quantity, dtype=float)
    if energy.ndim != 1 or quantity.shape != energy.shape:
        raise ValueError("energy_eV and quantity must be matching 1-D arrays.")
    if not np.all(np.isfinite(energy)) or np.any(np.diff(energy) <= 0):
        raise ValueError("energy_eV must be finite and strictly increasing.")
    if initial_fit_range_eV is None:
        detected_edge = detect_tauc_edge(
            energy, quantity, transition, search_range_eV=edge_search_range_eV
        )
        initial_fit_range_eV = edge_centered_fit_range(
            detected_edge, edge_window_fraction
        )
    else:
        try:
            detected_edge = detect_tauc_edge(
                energy, quantity, transition, search_range_eV=edge_search_range_eV
            )
        except ValueError:
            # Edge detection is diagnostic when the caller provides a range;
            # the supplied fit window remains usable without a detected edge.
            detected_edge = np.nan
    lo0, hi0 = map(float, initial_fit_range_eV)
    width = hi0-lo0
    if width <= 0 or midpoint_step_eV <= 0 or minimum_step_eV <= 0:
        raise ValueError("Fit range width and midpoint steps must be positive.")
    midpoint0 = (lo0+hi0)/2
    midpoint, current = midpoint0, _tauc_spectrum_fit(
        energy, quantity, transition, (lo0, hi0), minimum_points, bandgap_bounds_eV
    )
    best_midpoint, best = midpoint, current
    rows = [{"direction": "initial", "search_step_eV": 0.0, **current}]
    tested = [(midpoint, current)]
    if (not current["physical_fit"]
            and maximum_midpoint_shift_eV > 0):
        recovery_step = max(minimum_step_eV, midpoint_step_eV)
        scan_intervals = max(1, int(np.ceil(
            maximum_midpoint_shift_eV/recovery_step
        )))
        scan_midpoints = np.linspace(
            midpoint0-maximum_midpoint_shift_eV,
            midpoint0+maximum_midpoint_shift_eV,
            2*scan_intervals+1,
        )
        recovery_candidates = []
        for scan_midpoint in scan_midpoints:
            scan_range = (scan_midpoint-width/2, scan_midpoint+width/2)
            stats = _tauc_spectrum_fit(
                energy, quantity, transition, scan_range,
                minimum_points, bandgap_bounds_eV,
            )
            rows.append({"direction": "nan_eg_recovery_scan",
                         "search_step_eV": recovery_step, **stats})
            tested.append((scan_midpoint, stats))
            if stats["search_eligible"] and stats["physical_fit"]:
                recovery_candidates.append((scan_midpoint, stats))
        if recovery_candidates:
            midpoint, current = max(
                recovery_candidates,
                key=lambda item: (item[1]["r_squared"], -item[1]["rmse"]),
            )
            best_midpoint, best = midpoint, current
    step = float(midpoint_step_eV)
    first_search_step = True
    midpoint_iterations = 0
    while first_search_step or step >= minimum_step_eV-1e-12:
        first_search_step = False
        midpoint_iterations += 1
        candidates = []
        for direction, direction_name in ((-1, "lower"), (1, "higher")):
            candidate_mid = midpoint + direction*step
            if abs(candidate_mid-midpoint0) > maximum_midpoint_shift_eV+1e-12:
                continue
            fit_range = (candidate_mid-width/2, candidate_mid+width/2)
            stats = _tauc_spectrum_fit(energy, quantity, transition, fit_range,
                                       minimum_points, bandgap_bounds_eV)
            rows.append({"direction": direction_name, "search_step_eV": step, **stats})
            tested.append((candidate_mid, stats))
            if stats["search_eligible"]:
                candidates.append((candidate_mid, stats))
        if candidates:
            if current["physical_fit"]:
                candidates = [item for item in candidates
                              if item[1]["physical_fit"]]
            elif any(item[1]["physical_fit"] for item in candidates):
                candidates = [item for item in candidates
                              if item[1]["physical_fit"]]
        if candidates:
            candidate_mid, candidate = max(
                candidates, key=lambda item: (item[1]["r_squared"], -item[1]["rmse"])
            )
            if _fit_candidate_improves(candidate, current):
                midpoint, current = candidate_mid, candidate
                best_midpoint, best = midpoint, current
                continue
        step /= 2

    stability_window = max(2*minimum_step_eV, 0.05)
    # Stability measures local numerical repeatability, separately from final
    # scientific acceptance (which also applies the configured Eg bounds).
    local = [stats["bandgap_eV"] for mid, stats in tested
             if (stats["search_eligible"] and stats["slope"] > 0
                 and np.isfinite(stats["bandgap_eV"]) and stats["bandgap_eV"] > 0
                 and abs(mid-best_midpoint) <= stability_window+1e-12)]
    span = float(np.ptp(local)) if len(local) >= 2 else np.nan
    # This sensitivity check is deliberately run only after the midpoint
    # search has selected its final interval. OLS already maximizes RÂ² jointly
    # over slope and intercept; these trials report rather than steer the fit.
    lo, hi = best_midpoint-width/2, best_midpoint+width/2
    ordinate = tauc_transform(energy, quantity, transition)
    selected = np.isfinite(ordinate) & (energy >= lo) & (energy <= hi)
    xfit, yfit = energy[selected], ordinate[selected]
    perturbations = np.round(np.arange(-0.05, 0.05001, 0.005), 10)
    sensitivity_rows = []
    baseline_r2 = float(best["r_squared"])
    for perturbation in perturbations:
        varied_slope = float(best["slope"]*(1+perturbation))
        predicted = varied_slope*xfit + float(best["intercept"])
        ss_res = float(np.sum((yfit-predicted)**2))
        ss_tot = float(np.sum((yfit-np.mean(yfit))**2)) if yfit.size else np.nan
        varied_r2 = 1-ss_res/ss_tot if ss_tot > 0 else np.nan
        sensitivity_rows.append({
            "slope_variation_fraction": float(perturbation),
            "slope": varied_slope,
            "intercept_fixed": float(best["intercept"]),
            "r_squared": float(varied_r2),
            "delta_r_squared": float(varied_r2-baseline_r2),
            "improves_r_squared": bool(varied_r2 > baseline_r2+1e-12),
        })
    sensitivity_best = max(sensitivity_rows, key=lambda row: row["r_squared"])
    if not best["physical_fit"]:
        sensitivity_rows = []
        sensitivity_best = {
            "slope_variation_fraction": np.nan,
            "slope": np.nan,
            "intercept_fixed": best["intercept"],
            "r_squared": np.nan,
            "delta_r_squared": np.nan,
            "improves_r_squared": False,
        }
    initial = rows[0]
    return {"initial_range_eV": (lo0, hi0), "initial_fit": _reported_tauc_fit(initial),
            "best_range_eV": (best_midpoint-width/2, best_midpoint+width/2),
            "best_fit": _reported_tauc_fit(best),
            "candidates": [_reported_tauc_fit(row) for row in rows],
            "midpoint_shift_eV": float(best_midpoint-midpoint0),
            "midpoint_iterations": midpoint_iterations,
            "search_moved": bool(abs(best_midpoint-midpoint0) > 1e-10),
            "detected_edge_eV": detected_edge,
            "edge_window_fraction": float(edge_window_fraction),
            "slope_sensitivity": sensitivity_rows,
            "best_slope_sensitivity": sensitivity_best,
            "slope_variation_improved_r_squared": bool(sensitivity_best["improves_r_squared"]),
            "local_bandgap_span_eV": span,
            "stability_verified": len(local) >= 2,
            "stability_pass": bool(np.isfinite(span) and span <= stability_tolerance_eV),
            "best_fit_accepted": bool(best["accepted"]
                                       and best["r_squared"] >= minimum_r_squared)}


def optimize_tauc_map(quantity_cube, energy_eV, mask=None, *, transition="direct_allowed",
                      fit_range_eV=(2.0, 3.0), max_midpoint_shift_eV=0.20,
                      midpoint_step_eV=0.05, min_step_eV=0.0125,
                      min_points=6, bandgap_bounds_eV=(0.5, 3.5),
                      minimum_r_squared=0.90, progress_callback=None):
    """Optimise a fixed-width Tauc interval independently for every pixel.

    If the current Eg is non-finite, finite-Eg candidates take priority. Once Eg is finite, R-squared is maximised among finite-Eg candidates. Otherwise the midpoint step is halved. Eg bounds, positive slope, and minimum R-squared remain final acceptance criteria.
    """
    q = np.asarray(quantity_cube, dtype=float)
    energy = np.asarray(energy_eV, dtype=float)
    if q.ndim != 3 or q.shape[-1] != energy.size:
        raise ValueError("quantity_cube must have shape (lines, samples, bands) matching energy_eV")
    if energy.ndim != 1 or not np.all(np.isfinite(energy)):
        raise ValueError("energy_eV must be a finite 1-D array")
    order = np.argsort(energy)
    energy, q = energy[order], q[..., order]
    if np.any(np.diff(energy) <= 0):
        raise ValueError("energy_eV must contain unique values")
    mask = np.ones(q.shape[:2], bool) if mask is None else np.asarray(mask, bool)
    if mask.shape != q.shape[:2]:
        raise ValueError("mask shape must match the spatial dimensions")
    lo0, hi0 = map(float, fit_range_eV)
    width = hi0-lo0
    if width <= 0 or midpoint_step_eV <= 0 or min_step_eV <= 0:
        raise ValueError("Fit range width and optimisation steps must be positive")
    flat, inside = q.reshape(-1, q.shape[-1]), mask.ravel()
    npx, mid0 = flat.shape[0], (lo0+hi0)/2
    mid = np.full(npx, mid0); step = np.full(npx, float(midpoint_step_eV))
    best = [np.full(npx, np.nan) for _ in range(5)]  # slope, intercept, R2, RMSE, Eg
    best_n = np.zeros(npx, np.int32)

    def evaluate(midpoints, target_mask=None):
        bounds = np.round(np.column_stack((midpoints-width/2, midpoints+width/2)), 9)
        unique, inv = np.unique(bounds, axis=0, return_inverse=True)
        vals = [np.full(npx, np.nan) for _ in range(5)]
        counts = np.zeros(npx, np.int32)
        selected_pixels = inside if target_mask is None else inside & target_mask
        for k, (lo, hi) in enumerate(unique):
            ids = np.flatnonzero((inv == k) & selected_pixels)
            if ids.size == 0:
                continue
            bands = (energy >= lo) & (energy <= hi)
            if bands.sum() < min_points:
                continue
            y = tauc_transform(energy[bands][None, :], flat[ids][:, bands], transition)
            fitted = _fit_group(y, energy[bands], min_points)
            for dest, src in zip(vals, fitted[:5]): dest[ids] = src
            counts[ids] = fitted[5]
        eligible = (selected_pixels & (counts >= min_points)
                    & np.isfinite(vals[2]) & np.isfinite(vals[3]))
        return vals, counts, eligible

    vals, counts, eligible = evaluate(mid)
    for dst, src in zip(best, vals): dst[eligible] = src[eligible]
    best_n[eligible] = counts[eligible]
    if progress_callback is not None:
        progress_callback({"stage": "initial_fit", "iteration": 0,
                           "total_iterations": None,
                           "active_pixels": int(inside.sum()),
                           "recovered_pixels": 0})
    physical_current = np.isfinite(best[0]) & (best[0] > 0) & np.isfinite(best[4]) & (best[4] > 0)
    recovery_ids = inside & ~physical_current
    if recovery_ids.any() and max_midpoint_shift_eV > 0:
        recovery_step = max(min_step_eV, midpoint_step_eV)
        scan_intervals = max(1, int(np.ceil(
            max_midpoint_shift_eV/recovery_step
        )))
        scan_midpoints = np.linspace(
            mid0-max_midpoint_shift_eV,
            mid0+max_midpoint_shift_eV,
            2*scan_intervals+1,
        )
        recovered = np.zeros(npx, dtype=bool)
        recovery_best = [np.full(npx, np.nan) for _ in range(5)]
        recovery_counts = np.zeros(npx, np.int32)
        recovery_midpoints = np.full(npx, mid0, dtype=float)
        for scan_index, scan_midpoint in enumerate(scan_midpoints, start=1):
            scan_mids = np.full(npx, scan_midpoint, dtype=float)
            scan_vals, scan_counts, scan_eligible = evaluate(
                scan_mids, target_mask=recovery_ids,
            )
            scan_physical = (np.isfinite(scan_vals[0]) & (scan_vals[0] > 0)
                             & np.isfinite(scan_vals[4]) & (scan_vals[4] > 0))
            usable = recovery_ids & scan_eligible & scan_physical
            better = usable & (
                ~recovered | ~np.isfinite(recovery_best[2])
                | (scan_vals[2] > recovery_best[2]+1e-10)
                | ((np.abs(scan_vals[2]-recovery_best[2]) <= 1e-10)
                   & (scan_vals[3] < recovery_best[3]-1e-12))
            )
            for dst, src in zip(recovery_best, scan_vals):
                dst[better] = src[better]
            recovery_counts[better] = scan_counts[better]
            recovery_midpoints[better] = scan_midpoint
            recovered[better] = True
            if (progress_callback is not None
                    and (scan_index % 10 == 0 or scan_index == len(scan_midpoints))):
                progress_callback({
                    "stage": "nan_eg_recovery_scan",
                    "iteration": scan_index,
                    "total_iterations": len(scan_midpoints),
                    "active_pixels": int(recovery_ids.sum()),
                    "recovered_pixels": int(recovered.sum()),
                })
        for dst, src in zip(best, recovery_best): dst[recovered] = src[recovered]
        best_n[recovered] = recovery_counts[recovered]
        mid[recovered] = recovery_midpoints[recovered]
    first_search_step = True
    midpoint_iterations = 0
    for iteration in range(1, 101):
        active = inside & (first_search_step | (step >= min_step_eV-1e-12))
        first_search_step = False
        if not active.any(): break
        midpoint_iterations += 1
        candidates = []
        for direction in (-1.0, 1.0):
            cmid = mid + direction*step
            allowed = active & (np.abs(cmid-mid0) <= max_midpoint_shift_eV+1e-12)
            cv, cn, ce = evaluate(cmid)
            ce &= allowed
            candidates.append((direction, cv, cn, ce))
        chosen = np.zeros(npx, bool)
        chosen_vals = [np.full(npx, np.nan) for _ in range(5)]
        chosen_n = np.zeros(npx, np.int32)
        for direction, cv, cn, ce in candidates:
            current_physical = (np.isfinite(best[0]) & (best[0] > 0)
                                & np.isfinite(best[4]) & (best[4] > 0))
            candidate_physical = (np.isfinite(cv[0]) & (cv[0] > 0)
                                  & np.isfinite(cv[4]) & (cv[4] > 0))
            r2_improves = (
                ~np.isfinite(best[2]) | (cv[2] > best[2]+1e-10)
                | ((np.abs(cv[2]-best[2]) <= 1e-10)
                   & (cv[3] < best[3]-1e-12))
            )
            physical_rescue = ~current_physical & candidate_physical
            physical_status_matches = current_physical == candidate_physical
            improves = ce & (physical_rescue | (physical_status_matches & r2_improves))
            chosen_physical = (np.isfinite(chosen_vals[0]) & (chosen_vals[0] > 0)
                               & np.isfinite(chosen_vals[4]) & (chosen_vals[4] > 0))
            candidate_better_than_chosen = (
                ~chosen
                | (candidate_physical & ~chosen_physical)
                | ((candidate_physical == chosen_physical)
                   & (~np.isfinite(chosen_vals[2])
                      | (cv[2] > chosen_vals[2]+1e-10)
                      | ((np.abs(cv[2]-chosen_vals[2]) <= 1e-10)
                         & (cv[3] < chosen_vals[3]-1e-12))))
            )
            improves &= candidate_better_than_chosen
            for dst, src in zip(chosen_vals, cv): dst[improves] = src[improves]
            chosen_n[improves] = cn[improves]
            chosen[improves] = True
            # Store direction only for the selected candidate.
            if 'chosen_dir' not in locals(): chosen_dir = np.zeros(npx)
            chosen_dir[improves] = direction
        mid[chosen] += chosen_dir[chosen]*step[chosen]
        for dst, src in zip(best, chosen_vals): dst[chosen] = src[chosen]
        best_n[chosen] = chosen_n[chosen]
        step[active & ~chosen] /= 2
        chosen_dir = np.zeros(npx)
        if progress_callback is not None and (
                iteration == 1 or iteration % 5 == 0 or not (inside & (step >= min_step_eV-1e-12)).any()):
            progress_callback({
                "stage": "midpoint_refinement",
                "iteration": iteration,
                "total_iterations": None,
                "active_pixels": int(active.sum()),
                "recovered_pixels": int(chosen.sum()),
            })
    fit_min, fit_max = mid-width/2, mid+width/2
    eg_lo, eg_hi = map(float, bandgap_bounds_eV)
    accepted = (inside & (best_n >= min_points) & np.isfinite(best[4]) &
                (best[4] > 0) & (best[4] >= eg_lo) & (best[4] <= eg_hi) &
                np.isfinite(best[2]) & (best[2] >= minimum_r_squared) & (best[0] > 0))
    def img(a, fill=np.nan):
        out = np.full(npx, fill, dtype=float); out[inside] = a[inside]; return out.reshape(mask.shape)
    physical_fit = (np.isfinite(best[0]) & (best[0] > 0)
                    & np.isfinite(best[4]) & (best[4] > 0))
    return {"bandgap_eV": img(np.where(accepted, best[4], np.nan)),
            "r_squared": img(best[2]), "slope": img(np.where(physical_fit, best[0], np.nan)),
            "intercept": img(best[1]), "rmse": img(best[3]),
            "fit_points": img(best_n, 0), "accepted_mask": accepted.reshape(mask.shape),
            "fit_min_eV": img(fit_min), "fit_max_eV": img(fit_max),
            "midpoint_eV": img(mid), "midpoint_shift_eV": img(mid-mid0),
            "midpoint_iterations": midpoint_iterations}


def bandgap_from_cube(cube, *, method="reflection", transition="direct_allowed",
                      fit_range_eV=None, mask=None, thickness_nm=None,
                      edge_window_fraction=0.30,
                      edge_search_range_eV=None,
                      reflectance_floor=1e-12, transmission_floor=1e-12,
                      max_midpoint_shift_eV=0.20, midpoint_step_eV=0.05,
                      min_step_eV=0.0125, min_points=6,
                      bandgap_bounds_eV=(0.5, 3.5), minimum_r_squared=0.90,
                      progress_callback=None):
    """Run pixelwise bandgap analysis on a HyperspectralCube.

    ``method='reflection'`` expects calibrated reflectance R and uses
    pseudo-absorbance -log10(R). ``method='transmission'`` expects calibrated
    transmission T and requires ``thickness_nm``; alpha=-ln(T)/d in cm^-1.
    """
    if cube.wavelengths is None:
        raise ValueError("Cube wavelengths are required for bandgap analysis")
    data = np.asarray(cube.data, dtype=float)
    wavelengths = np.asarray(cube.wavelengths, dtype=float)
    if method == "reflection":
        quantity = -np.log10(np.maximum(data, reflectance_floor))
        quantity[(data <= 0) | ~np.isfinite(data)] = np.nan
    elif method == "transmission":
        if thickness_nm is None or not np.isfinite(thickness_nm) or thickness_nm <= 0:
            raise ValueError("A positive thickness_nm is required for transmission mode")
        thickness_cm = float(thickness_nm)*1e-7
        quantity = -np.log(np.maximum(data, transmission_floor))/thickness_cm
        quantity[(data <= 0) | (data > 1) | ~np.isfinite(data)] = np.nan
    else:
        raise ValueError("method must be 'reflection' or 'transmission'")
    energy = HC_EV_NM/wavelengths
    order = np.argsort(energy)
    energy = energy[order]
    quantity = quantity[..., order]
    spatial_mask = (np.ones(quantity.shape[:2], dtype=bool) if mask is None
                    else np.asarray(mask, dtype=bool))
    if spatial_mask.shape != quantity.shape[:2]:
        raise ValueError("mask shape must match cube spatial dimensions")
    detected_edge = None
    if fit_range_eV is None:
        mean_quantity = np.nanmean(quantity[spatial_mask], axis=0)
        detected_edge = detect_tauc_edge(
            energy, mean_quantity, transition,
            search_range_eV=edge_search_range_eV,
        )
        fit_range_eV = edge_centered_fit_range(detected_edge, edge_window_fraction)
    # Optimiser also sorts, but the quantity is already sorted here.
    maps = optimize_tauc_map(quantity, energy, spatial_mask, transition=transition,
        fit_range_eV=fit_range_eV, max_midpoint_shift_eV=max_midpoint_shift_eV,
        midpoint_step_eV=midpoint_step_eV, min_step_eV=min_step_eV,
        min_points=min_points, bandgap_bounds_eV=bandgap_bounds_eV,
        minimum_r_squared=minimum_r_squared,
        progress_callback=progress_callback)
    midpoint_iterations = maps.pop("midpoint_iterations")
    return BandgapResult(**maps, energy_eV=energy, tauc_cube=tauc_transform(energy[None,None,:], quantity, transition),
        method=method, transition=transition,
        metadata={"fit_range_eV": tuple(fit_range_eV),
                  "detected_edge_eV": detected_edge,
                  "edge_window_fraction": edge_window_fraction,
                  "midpoint_iterations": midpoint_iterations,
                  "thickness_nm": thickness_nm,
                  "interpretation": "pseudo-bandgap from reflectance" if method == "reflection" else "Beer-Lambert optical bandgap estimate"})

