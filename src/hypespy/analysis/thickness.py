"""Exploratory reflectance-fringe thickness estimates for thin films.

The estimator uses the separation of successive extrema of the same type in
inverse wavelength. It assumes approximately constant refractive index over
the selected wavelength interval and reports estimates for each supplied
index. It is not a Fresnel/transfer-matrix fit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import find_peaks, savgol_filter


@dataclass
class FringeDetectionResult:
    """Extrema and interpolated envelopes for one reflectance spectrum."""

    wavelengths_nm: np.ndarray
    reflectance: np.ndarray
    detection_reflectance: np.ndarray
    maxima_indices: np.ndarray
    minima_indices: np.ndarray
    maxima_wavelengths_nm: np.ndarray
    minima_wavelengths_nm: np.ndarray
    maxima_reflectance: np.ndarray
    minima_reflectance: np.ndarray
    upper_envelope: np.ndarray
    lower_envelope: np.ndarray
    prominence_used: float


@dataclass
class SpectrumThicknessResult:
    """Envelope-method estimate and diagnostics for a single spectrum."""

    optical_thickness_nm: float
    thickness_nm_by_index: dict[float, float]
    thickness_spread_nm_by_index: dict[float, float]
    fringe_spacing_inv_nm: float
    fringe_spacing_std_inv_nm: float
    fit_rmse_fringe_orders: float
    maxima_count: int
    minima_count: int
    fit_r_squared: float
    polarity_disagreement_fraction: float
    spacing_cv: float
    quality_score: float
    confidence: str
    confidence_code: int
    valid: bool
    reason: str
    fringe_detection: FringeDetectionResult


@dataclass
class ThicknessMapResult:
    """Pixelwise thickness maps and fringe-quality diagnostics."""

    thickness_maps_nm: dict[float, np.ndarray]
    thickness_spread_maps_nm: dict[float, np.ndarray]
    optical_thickness_nm: np.ndarray
    fringe_spacing_inv_nm: np.ndarray
    fringe_spacing_std_inv_nm: np.ndarray
    fit_rmse_fringe_orders: np.ndarray
    maxima_count: np.ndarray
    minima_count: np.ndarray
    fit_r_squared: np.ndarray
    polarity_disagreement_fraction: np.ndarray
    spacing_cv: np.ndarray
    quality_score: np.ndarray
    confidence_code: np.ndarray
    validity_code: np.ndarray
    valid_mask: np.ndarray
    metadata: dict[str, Any]


def _validate_axis(wavelengths_nm):
    wavelengths = np.asarray(wavelengths_nm, dtype=float)
    if wavelengths.ndim != 1 or wavelengths.size < 5:
        raise ValueError("wavelengths_nm must be a 1D array with at least five values")
    if not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
        raise ValueError("wavelengths_nm must contain finite positive values")
    order = np.argsort(wavelengths)
    sorted_wavelengths = wavelengths[order]
    if np.any(np.diff(sorted_wavelengths) <= 0):
        raise ValueError("wavelengths_nm must contain unique values")
    return sorted_wavelengths, order


def _separated_peaks(indices, prominence_values, wavelengths, min_distance_nm):
    indices = np.asarray(indices, dtype=int)
    if min_distance_nm is None or min_distance_nm <= 0 or indices.size < 2:
        return indices
    prominence_values = np.asarray(prominence_values, dtype=float)
    ranked = indices[np.argsort(prominence_values)[::-1]]
    kept = []
    for index in ranked:
        if all(abs(wavelengths[index] - wavelengths[other]) >= min_distance_nm
               for other in kept):
            kept.append(int(index))
    return np.asarray(sorted(kept), dtype=int)


def detect_reflectance_fringes(
    wavelengths_nm,
    reflectance,
    *,
    wavelength_range_nm=None,
    smoothing_window=None,
    smoothing_polyorder=2,
    prominence=None,
    min_distance_nm=None,
):
    """Detect reflectance maxima/minima and construct non-extrapolated envelopes.

    NaN and infinite reflectance values are ignored. Detection is performed
    separately on contiguous finite segments, so missing spectral samples are
    not bridged. Savitzky-Golay filtering, when requested, affects detection
    positions only; the returned reflectance and envelope values use the
    original spectrum.

    ``prominence`` is in reflectance units. If omitted, it is set to five
    percent of the spectrum's 5th-to-95th percentile range in the selected
    wavelength interval.
    """
    wavelengths, order = _validate_axis(wavelengths_nm)
    values = np.asarray(reflectance, dtype=float)
    if values.ndim != 1 or values.size != order.size:
        raise ValueError("reflectance must be a 1D array matching wavelengths_nm")
    values = values[order]

    in_range = np.ones(wavelengths.size, dtype=bool)
    if wavelength_range_nm is not None:
        low, high = map(float, wavelength_range_nm)
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError("wavelength_range_nm must be finite and increasing")
        in_range = (wavelengths >= low) & (wavelengths <= high)
        if in_range.sum() < 5:
            raise ValueError("wavelength_range_nm must include at least five bands")

    if smoothing_window is not None:
        smoothing_window = int(smoothing_window)
        smoothing_polyorder = int(smoothing_polyorder)
        if smoothing_window < 3 or smoothing_window % 2 == 0:
            raise ValueError("smoothing_window must be an odd integer >= 3")
        if smoothing_polyorder < 0 or smoothing_polyorder >= smoothing_window:
            raise ValueError("smoothing_polyorder must be >= 0 and smaller than the window")
    if min_distance_nm is not None and (not np.isfinite(min_distance_nm) or min_distance_nm < 0):
        raise ValueError("min_distance_nm must be finite and non-negative")

    selected = in_range & np.isfinite(values)
    finite_values = values[selected]
    if finite_values.size:
        spread = float(np.percentile(finite_values, 95) - np.percentile(finite_values, 5))
    else:
        spread = 0.0
    prominence_used = (0.05 * spread if prominence is None else float(prominence))
    if not np.isfinite(prominence_used) or prominence_used < 0:
        raise ValueError("prominence must be finite and non-negative")

    detection = np.full(values.shape, np.nan, dtype=float)
    maxima, minima = [], []
    starts = np.flatnonzero(selected & ~np.r_[False, selected[:-1]])
    ends = np.flatnonzero(selected & ~np.r_[selected[1:], False]) + 1
    for start, end in zip(starts, ends):
        segment = values[start:end]
        if segment.size < 3:
            continue
        filtered = segment
        if smoothing_window is not None and segment.size >= smoothing_window:
            filtered = savgol_filter(segment, smoothing_window, smoothing_polyorder)
        detection[start:end] = filtered
        peak_indices, peak_properties = find_peaks(filtered, prominence=prominence_used)
        trough_indices, trough_properties = find_peaks(-filtered, prominence=prominence_used)
        peak_indices = _separated_peaks(
            peak_indices, peak_properties.get("prominences", []),
            wavelengths[start:end], min_distance_nm,
        )
        trough_indices = _separated_peaks(
            trough_indices, trough_properties.get("prominences", []),
            wavelengths[start:end], min_distance_nm,
        )
        maxima.extend((peak_indices + start).tolist())
        minima.extend((trough_indices + start).tolist())

    maxima = np.asarray(sorted(maxima), dtype=int)
    minima = np.asarray(sorted(minima), dtype=int)

    def envelope(indices):
        output = np.full(values.shape, np.nan, dtype=float)
        for start, end in zip(starts, ends):
            segment_indices = indices[(indices >= start) & (indices < end)]
            if segment_indices.size < 2:
                continue
            x = wavelengths[segment_indices]
            inside = ((wavelengths >= x[0]) & (wavelengths <= x[-1])
                      & in_range & (np.arange(wavelengths.size) >= start)
                      & (np.arange(wavelengths.size) < end))
            output[inside] = np.interp(wavelengths[inside], x, values[segment_indices])
        return output

    return FringeDetectionResult(
        wavelengths_nm=wavelengths,
        reflectance=values,
        detection_reflectance=detection,
        maxima_indices=maxima,
        minima_indices=minima,
        maxima_wavelengths_nm=wavelengths[maxima],
        minima_wavelengths_nm=wavelengths[minima],
        maxima_reflectance=values[maxima],
        minima_reflectance=values[minima],
        upper_envelope=envelope(maxima),
        lower_envelope=envelope(minima),
        prominence_used=prominence_used,
    )


def _fringe_order_fit(extrema_wavelengths_nm):
    """Fit same-polarity fringe order against inverse wavelength."""
    q = np.sort(1.0 / np.asarray(extrema_wavelengths_nm, dtype=float))
    if q.size < 2:
        return np.nan, np.nan, np.nan
    orders = np.arange(q.size, dtype=float)
    slope, intercept = np.polyfit(q, orders, 1)
    predicted = slope * q + intercept
    residual = orders - predicted
    if q.size < 3:
        r_squared = np.nan
    else:
        total = float(np.sum((orders - orders.mean()) ** 2))
        r_squared = 1.0 - float(np.sum(residual ** 2)) / total if total > 0 else np.nan
    return float(slope), float(r_squared), float(np.sqrt(np.mean(residual ** 2)))


def estimate_thickness_from_envelope(
    wavelengths_nm,
    reflectance,
    *,
    refractive_indices=(1.5, 2.0, 2.5, 3.0),
    wavelength_range_nm=None,
    smoothing_window=None,
    smoothing_polyorder=2,
    prominence=None,
    min_distance_nm=None,
    min_extrema_per_type=2,
    max_polarity_disagreement=0.30,
    max_spacing_cv=0.35,
    minimum_fit_r_squared=0.90,
):
    """Estimate optical/physical thickness from one reflectance spectrum.

    Same-polarity maxima and minima are fitted separately as order versus
    inverse wavelength. Their optical-thickness estimates are compared and
    combined. Physical thickness is optical thickness divided by each supplied
    refractive index. The method assumes detected same-polarity fringes are
    consecutive; it does not infer missing fringe orders.

    Confidence codes are 0=invalid, 1=low, 2=medium, and 3=high. The numeric
    quality score is a heuristic; retain the diagnostic maps alongside it.
    """
    indices = tuple(float(value) for value in refractive_indices)
    if not indices or any(not np.isfinite(value) or value <= 0 for value in indices):
        raise ValueError("refractive_indices must contain finite positive values")
    if len(set(indices)) != len(indices):
        raise ValueError("refractive_indices must be unique")
    min_extrema_per_type = int(min_extrema_per_type)
    if min_extrema_per_type < 2:
        raise ValueError("min_extrema_per_type must be at least 2")
    if not 0 < max_polarity_disagreement < 1:
        raise ValueError("max_polarity_disagreement must be between 0 and 1")
    if (not np.isfinite(max_spacing_cv) or max_spacing_cv <= 0
            or not np.isfinite(minimum_fit_r_squared)
            or not 0 < minimum_fit_r_squared <= 1):
        raise ValueError("max_spacing_cv and minimum_fit_r_squared must be positive")

    detected = detect_reflectance_fringes(
        wavelengths_nm, reflectance,
        wavelength_range_nm=wavelength_range_nm,
        smoothing_window=smoothing_window,
        smoothing_polyorder=smoothing_polyorder,
        prominence=prominence,
        min_distance_nm=min_distance_nm,
    )
    max_count, min_count = detected.maxima_wavelengths_nm.size, detected.minima_wavelengths_nm.size
    empty_map = {index: np.nan for index in indices}
    invalid = dict(
        optical_thickness_nm=np.nan,
        thickness_nm_by_index=empty_map.copy(),
        thickness_spread_nm_by_index=empty_map.copy(),
        fringe_spacing_inv_nm=np.nan,
        fringe_spacing_std_inv_nm=np.nan,
        fit_rmse_fringe_orders=np.nan,
        maxima_count=int(max_count), minima_count=int(min_count),
        fit_r_squared=np.nan, polarity_disagreement_fraction=np.nan,
        spacing_cv=np.nan, quality_score=0.0, confidence="invalid",
        confidence_code=0, valid=False, reason="insufficient maxima/minima",
        fringe_detection=detected,
    )
    if min(max_count, min_count) < min_extrema_per_type:
        return SpectrumThicknessResult(**invalid)

    max_slope, max_r2, max_rmse = _fringe_order_fit(detected.maxima_wavelengths_nm)
    min_slope, min_r2, min_rmse = _fringe_order_fit(detected.minima_wavelengths_nm)
    optical_by_polarity = np.asarray((max_slope / 2.0, min_slope / 2.0))
    if not np.all(np.isfinite(optical_by_polarity)) or np.any(optical_by_polarity <= 0):
        invalid["reason"] = "non-positive or non-finite fringe-order slope"
        return SpectrumThicknessResult(**invalid)
    optical = float(np.median(optical_by_polarity))
    disagreement = float(abs(optical_by_polarity[0] - optical_by_polarity[1]) / optical)

    q_gaps = np.concatenate((
        np.diff(1.0 / detected.maxima_wavelengths_nm),
        np.diff(1.0 / detected.minima_wavelengths_nm),
    ))
    q_gaps = np.abs(q_gaps)
    spacing = float(1.0 / (2.0 * optical))
    gap_median = float(np.median(q_gaps))
    gap_mad = float(1.4826 * np.median(np.abs(q_gaps - gap_median)))
    spacing_cv = float(gap_mad / gap_median) if gap_median > 0 else np.inf
    fit_values = [value for value in (max_r2, min_r2) if np.isfinite(value)]
    fit_r2 = float(min(fit_values)) if fit_values else np.nan
    fit_rmse = float(max(max_rmse, min_rmse))

    reason = "accepted"
    valid = True
    if disagreement > max_polarity_disagreement:
        valid, reason = False, "maxima and minima thickness estimates disagree"
    elif spacing_cv > max_spacing_cv:
        valid, reason = False, "same-polarity fringe spacing is inconsistent"
    elif np.isfinite(fit_r2) and fit_r2 < minimum_fit_r_squared:
        valid, reason = False, "fringe-order fit R-squared below threshold"

    if not valid:
        return SpectrumThicknessResult(**{
            **invalid,
            "reason": reason,
            "fit_r_squared": fit_r2,
            "fit_rmse_fringe_orders": fit_rmse,
            "polarity_disagreement_fraction": disagreement,
            "spacing_cv": spacing_cv,
        })

    balanced_count = min(max_count, min_count)
    if balanced_count >= 4 and np.isfinite(fit_r2) and fit_r2 >= 0.95:
        confidence, confidence_code = "high", 3
    elif balanced_count >= 3:
        confidence, confidence_code = "medium", 2
    else:
        confidence, confidence_code = "low", 1
    count_factor = min(1.0, balanced_count / 4.0)
    agreement_factor = max(0.0, 1.0 - disagreement / max_polarity_disagreement)
    spacing_factor = max(0.0, 1.0 - spacing_cv / max_spacing_cv)
    fit_factor = 0.5 if not np.isfinite(fit_r2) else max(0.0, min(1.0, fit_r2))
    score = float(count_factor * agreement_factor * spacing_factor * fit_factor)
    spread_optical = float(np.std(optical_by_polarity, ddof=1))
    thickness_by_n = {index: optical / index for index in indices}
    spread_by_n = {index: spread_optical / index for index in indices}
    return SpectrumThicknessResult(
        optical_thickness_nm=optical,
        thickness_nm_by_index=thickness_by_n,
        thickness_spread_nm_by_index=spread_by_n,
        fringe_spacing_inv_nm=spacing,
        fringe_spacing_std_inv_nm=gap_mad,
        fit_rmse_fringe_orders=fit_rmse,
        maxima_count=int(max_count), minima_count=int(detected.minima_wavelengths_nm.size),
        fit_r_squared=fit_r2,
        polarity_disagreement_fraction=disagreement,
        spacing_cv=spacing_cv, quality_score=score,
        confidence=confidence, confidence_code=confidence_code,
        valid=True, reason="accepted", fringe_detection=detected,
    )


def estimate_thickness_map(
    cube,
    mask=None,
    *,
    refractive_indices=(1.5, 2.0, 2.5, 3.0),
    wavelength_range_nm=None,
    smoothing_window=None,
    smoothing_polyorder=2,
    prominence=None,
    min_distance_nm=None,
    min_extrema_per_type=2,
    max_polarity_disagreement=0.30,
    max_spacing_cv=0.35,
    minimum_fit_r_squared=0.90,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    progress_interval=5000,
):
    """Estimate envelope-method thickness maps inside a spatial mask.

    The reflectance data are read directly from ``cube.data``. The mask must
    match the cube's (lines, samples) shape. No spatial filtering is applied.
    """
    if cube.wavelengths is None:
        raise ValueError("Cube wavelengths are required for thickness analysis")
    data = np.asarray(cube.data, dtype=float)
    wavelengths = np.asarray(cube.wavelengths, dtype=float)
    if data.ndim != 3 or data.shape[-1] != wavelengths.size:
        raise ValueError("Cube reflectance data and wavelengths are inconsistent")
    spatial_mask = (np.ones(data.shape[:2], dtype=bool) if mask is None
                    else np.asarray(mask, dtype=bool))
    if spatial_mask.shape != data.shape[:2]:
        raise ValueError("mask shape must match cube spatial dimensions")
    indices = tuple(float(value) for value in refractive_indices)
    if not indices or any(not np.isfinite(value) or value <= 0 for value in indices):
        raise ValueError("refractive_indices must contain finite positive values")
    if len(set(indices)) != len(indices):
        raise ValueError("refractive_indices must be unique")
    _validate_axis(wavelengths)

    shape = data.shape[:2]
    def float_map():
        return np.full(shape, np.nan, dtype=float)

    float_maps = float_map
    thickness_maps = {index: float_maps() for index in indices}
    spread_maps = {index: float_maps() for index in indices}
    optical_map, spacing_map, spacing_std_map = float_maps(), float_maps(), float_maps()
    r2_map, rmse_map, disagreement_map, spacing_cv_map, quality_map = (
        float_maps() for _ in range(5)
    )
    max_count_map = np.zeros(shape, dtype=np.uint16)
    min_count_map = np.zeros(shape, dtype=np.uint16)
    confidence_map = np.zeros(shape, dtype=np.uint8)
    validity_map = np.zeros(shape, dtype=np.uint8)
    valid_map = np.zeros(shape, dtype=bool)
    reason_codes = {
        "insufficient maxima/minima": 1,
        "non-positive or non-finite fringe-order slope": 2,
        "maxima and minima thickness estimates disagree": 3,
        "same-polarity fringe spacing is inconsistent": 4,
        "fringe-order fit R-squared below threshold": 5,
        "accepted": 6,
    }
    locations = np.argwhere(spatial_mask)
    total = len(locations)
    if progress_interval <= 0:
        raise ValueError("progress_interval must be positive")

    for done, (row, col) in enumerate(locations, start=1):
        result = estimate_thickness_from_envelope(
            wavelengths, data[row, col],
            refractive_indices=indices,
            wavelength_range_nm=wavelength_range_nm,
            smoothing_window=smoothing_window,
            smoothing_polyorder=smoothing_polyorder,
            prominence=prominence,
            min_distance_nm=min_distance_nm,
            min_extrema_per_type=min_extrema_per_type,
            max_polarity_disagreement=max_polarity_disagreement,
            max_spacing_cv=max_spacing_cv,
            minimum_fit_r_squared=minimum_fit_r_squared,
        )
        max_count_map[row, col] = result.maxima_count
        min_count_map[row, col] = result.minima_count
        confidence_map[row, col] = result.confidence_code
        validity_map[row, col] = reason_codes.get(result.reason, 255)
        if result.valid:
            valid_map[row, col] = True
            optical_map[row, col] = result.optical_thickness_nm
            spacing_map[row, col] = result.fringe_spacing_inv_nm
            spacing_std_map[row, col] = result.fringe_spacing_std_inv_nm
            r2_map[row, col] = result.fit_r_squared
            rmse_map[row, col] = result.fit_rmse_fringe_orders
            disagreement_map[row, col] = result.polarity_disagreement_fraction
            spacing_cv_map[row, col] = result.spacing_cv
            quality_map[row, col] = result.quality_score
            for index in indices:
                thickness_maps[index][row, col] = result.thickness_nm_by_index[index]
                spread_maps[index][row, col] = result.thickness_spread_nm_by_index[index]
        if progress_callback is not None and (
                done == total or done % progress_interval == 0):
            progress_callback({"pixels_done": done, "total_pixels": total,
                               "valid_pixels": int(valid_map.sum())})

    return ThicknessMapResult(
        thickness_maps_nm=thickness_maps,
        thickness_spread_maps_nm=spread_maps,
        optical_thickness_nm=optical_map,
        fringe_spacing_inv_nm=spacing_map,
        fringe_spacing_std_inv_nm=spacing_std_map,
        fit_rmse_fringe_orders=rmse_map,
        maxima_count=max_count_map,
        minima_count=min_count_map,
        fit_r_squared=r2_map,
        polarity_disagreement_fraction=disagreement_map,
        spacing_cv=spacing_cv_map,
        quality_score=quality_map,
        confidence_code=confidence_map,
        validity_code=validity_map,
        valid_mask=valid_map,
        metadata={
            "method": "same-polarity reflectance fringe spacing in inverse wavelength",
            "interpretation": "exploratory envelope-method thickness estimate",
            "refractive_indices": indices,
            "wavelength_range_nm": wavelength_range_nm,
            "smoothing_window": smoothing_window,
            "smoothing_polyorder": smoothing_polyorder,
            "prominence": prominence,
            "min_distance_nm": min_distance_nm,
            "min_extrema_per_type": min_extrema_per_type,
            "valid_pixels": int(valid_map.sum()),
            "masked_pixels": int(spatial_mask.sum()),
            "confidence_codes": {0: "invalid", 1: "low", 2: "medium", 3: "high"},
            "validity_codes": {0: "outside mask", 1: "insufficient extrema",
                               2: "non-positive fit slope", 3: "polarity disagreement",
                               4: "inconsistent fringe spacing", 5: "low fit R-squared",
                               6: "valid"},
        },
    )
