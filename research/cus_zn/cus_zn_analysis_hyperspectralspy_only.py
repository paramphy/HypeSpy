"""CuS-ZnS reflectance analysis using HyperspectralSpy APIs.

Edit the constants below to change the sample or analysis settings. Optional
thickness mapping uses the reusable HyperspectralSpy reflectance-fringe module.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import hyperspectralspy as hs
from hyperspectralspy.analysis import (
    bandgap_from_cube,
    detect_reflectance_fringes,
    optimize_tauc_spectrum,
    reflectance_to_pseudo_absorbance,
)
from hyperspectralspy.utils import select_roi_mask
from hyperspectralspy.visualization import close_figure
from hyperspectralspy.visualization.distribution import distribution_histogram
from hyperspectralspy.visualization.rgb import make_rgb_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("cus_zn_analysis")
CURRENT_STAGE = "startup"


# ----------------------------- User settings -----------------------------
HDR_FILE = Path("data/Kostiya/251113-2XA-T.hdr")
OUTPUT_ROOT = Path("results_new")
SAMPLE_NAME = None  # None uses the ENVI header name.
REFLECTANCE_SCALE_FACTOR = 10000.0
ROTATE_180 = False
WAVELENGTH_RANGE_NM = (450.0, 900.0)
CIRCLE_REFERENCE_RANGE_NM = (450.0, 850.0)
PIXEL_SIZE_MM = 0.06666666666666667  # ENVI header: 6.6667e-5 m.
ORIGIN_PIXEL_XY = None  # None uses the selected mask centroid.
FILM_MASK_MODE = "manual"  # "manual" or "auto_circle".
FORCE_NEW_ROI = False  # True disables loading the saved film mask.
ROI_MASK_FILE = None  # None saves under the sample output directory.
X_DIRECTION = 1
Y_DIRECTION = 1
ROI_SIZE_MM = (20.0, 2.0)
ROI_AXIS_ANGLE_DEG = 0.0
ROI_RECTANGLE_ANGLE_DEG = ROI_AXIS_ANGLE_DEG
ROI_POSITIONS_MM = (
    ("L11", 0.0, -15.0), ("L10", 0.0, -12.0),
    ("L09", 0.0, -9.0), ("L08", 0.0, -6.0),
    ("L07", 0.0, -3.0), ("L06", 0.0, 0.0),
    ("L05", 0.0, 3.0), ("L04", 0.0, 6.0),
    ("L03", 0.0, 9.0), ("L02", 0.0, 12.0),
    ("L01", 0.0, 15.0),
)
PCA_COMPONENTS = 5
CLUSTER_COUNTS = (2, 3, 4, 5)
CLUSTER_RANDOM_STATE = 42
CLUSTER_BATCH_SIZE = 4096
CLUSTER_N_INIT = 3
TAUC_TRANSITION = "direct_allowed"
# Choose "auto_edge" for the detected edge ± fraction, or "manual" to use
# the retained fixed interval from the previous analysis.
TAUC_FIT_RANGE_MODE = "manual"
TAUC_MANUAL_FIT_RANGE_EV = (2.1, 2.4)  # Only used if TAUC_FIT_RANGE_MODE is "manual".
TAUC_EDGE_WINDOW_FRACTION = 0.30
TAUC_EDGE_SEARCH_RANGE_EV = (2, 3.3)  # Tauc edge search interval, not a fit window.
TAUC_MAX_MIDPOINT_SHIFT_EV = 0.50
TAUC_MIDPOINT_STEP_EV = 0.01
TAUC_MIN_STEP_EV = 0.00125
TAUC_MIN_POINTS = 6
TAUC_BANDGAP_BOUNDS_EV = (1, 3)
TAUC_MINIMUM_R_SQUARED = 0.9
# Thickness map setting
THICKNESS_MAPPING_ENABLED = True
THICKNESS_WAVELENGTH_RANGE_NM = (650.0, 890.0)
THICKNESS_REFRACTIVE_INDICES = (3.16)
THICKNESS_SMOOTHING_WINDOW = 7
THICKNESS_SMOOTHING_POLYORDER = 2
THICKNESS_PROMINENCE = 0.03
THICKNESS_MIN_DISTANCE_NM = 20.0
THICKNESS_MIN_EXTREMA_PER_TYPE = 2
THICKNESS_MAX_POLARITY_DISAGREEMENT = 0.30
THICKNESS_MAX_SPACING_CV = 0.35
THICKNESS_MINIMUM_FIT_R_SQUARED = 0.90
# ---------------------------------------------------------------

def resolve_tauc_fit_range():
    mode = TAUC_FIT_RANGE_MODE.strip().lower()
    if mode == "auto_edge":
        return None
    if mode == "manual":
        lo, hi = map(float, TAUC_MANUAL_FIT_RANGE_EV)
        if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
            raise ValueError("TAUC_MANUAL_FIT_RANGE_EV must be finite and increasing")
        return lo, hi
    raise ValueError("TAUC_FIT_RANGE_MODE must be 'auto_edge' or 'manual'")


def set_stage(stage, message):
    global CURRENT_STAGE
    CURRENT_STAGE = stage
    LOGGER.info("%s", message)


def log_bandgap_progress(event):
    stage = event["stage"]
    if stage == "nan_eg_recovery_scan":
        LOGGER.info("Bandgap NaN-recovery scan %s/%s: recovered %s/%s pixels",
                    event["iteration"], event["total_iterations"],
                    f"{event['recovered_pixels']:,}", f"{event['active_pixels']:,}")
    elif stage == "midpoint_refinement":
        LOGGER.info("Bandgap midpoint iteration %s: active=%s, moved=%s pixels",
                    event["iteration"], f"{event['active_pixels']:,}",
                    f"{event['recovered_pixels']:,}")
    else:
        LOGGER.info("Bandgap initial fit: %s pixels in analysis mask",
                    f"{event['active_pixels']:,}")


def log_thickness_progress(event):
    LOGGER.info("Thickness fringe analysis: %s/%s film pixels; %s valid",
                f"{event['pixels_done']:,}", f"{event['total_pixels']:,}",
                f"{event['valid_pixels']:,}")


def save_figure(fig, path: Path) -> None:
    fig.savefig(path, dpi=240, bbox_inches="tight")
    close_figure(fig)


def write_spectra_csv(path: Path, wavelengths, spectra, labels) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("wavelength_nm", *labels))
        for i, wavelength in enumerate(wavelengths):
            writer.writerow((float(wavelength), *(float(s[i]) for s in spectra)))


def write_dicts_csv(path: Path, records) -> None:
    if not records:
        return
    fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def run_thickness_mapping(cube, film_mask, origin_pixel_xy, output):
    """Run the optional package thickness estimator and save its products."""
    set_stage("thickness mapping", "Estimating reflectance-fringe thickness maps")
    result = cube.analysis.thickness_envelope(
        mask=film_mask,
        refractive_indices=THICKNESS_REFRACTIVE_INDICES,
        wavelength_range_nm=THICKNESS_WAVELENGTH_RANGE_NM,
        smoothing_window=THICKNESS_SMOOTHING_WINDOW,
        smoothing_polyorder=THICKNESS_SMOOTHING_POLYORDER,
        prominence=THICKNESS_PROMINENCE,
        min_distance_nm=THICKNESS_MIN_DISTANCE_NM,
        min_extrema_per_type=THICKNESS_MIN_EXTREMA_PER_TYPE,
        max_polarity_disagreement=THICKNESS_MAX_POLARITY_DISAGREEMENT,
        max_spacing_cv=THICKNESS_MAX_SPACING_CV,
        minimum_fit_r_squared=THICKNESS_MINIMUM_FIT_R_SQUARED,
        progress_callback=log_thickness_progress,
    )
    thickness_out = output / "thickness"
    thickness_out.mkdir(exist_ok=True)
    LOGGER.info("Thickness map accepted %s/%s masked pixels",
                f"{result.metadata['valid_pixels']:,}",
                f"{result.metadata['masked_pixels']:,}")

    arrays = {
        "optical_thickness_nm": result.optical_thickness_nm,
        "fringe_spacing_inv_nm": result.fringe_spacing_inv_nm,
        "fringe_spacing_std_inv_nm": result.fringe_spacing_std_inv_nm,
        "maxima_count": result.maxima_count,
        "minima_count": result.minima_count,
        "fit_r_squared": result.fit_r_squared,
        "fit_rmse_fringe_orders": result.fit_rmse_fringe_orders,
        "polarity_disagreement_fraction": result.polarity_disagreement_fraction,
        "spacing_cv": result.spacing_cv,
        "quality_score": result.quality_score,
        "confidence_code": result.confidence_code,
        "validity_code": result.validity_code,
        "valid_mask": result.valid_mask,
    }
    for key, image in arrays.items():
        np.save(thickness_out / f"{key}.npy", image, allow_pickle=False)
    for index, image in result.thickness_maps_nm.items():
        np.save(thickness_out / f"thickness_n{index:.1f}.npy", image, allow_pickle=False)
        np.save(thickness_out / f"thickness_spread_n{index:.1f}.npy",
                result.thickness_spread_maps_nm[index], allow_pickle=False)

    finite_thickness = np.concatenate([
        image[np.isfinite(image)] for image in result.thickness_maps_nm.values()
        if np.isfinite(image).any()
    ]) if result.valid_mask.any() else np.array([], dtype=float)
    if finite_thickness.size:
        vmin, vmax = float(np.min(finite_thickness)), float(np.max(finite_thickness))
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
        image_artist = None
        for ax, (index, image) in zip(axes.flat, result.thickness_maps_nm.items()):
            image_artist = ax.imshow(image, origin="upper", cmap="turbo", vmin=vmin, vmax=vmax)
            ax.set(title=f"Assumed refractive index n={index:g}",
                   xlabel="Sample / column (pixel)", ylabel="Line / row (pixel)")
        fig.colorbar(image_artist, ax=axes.ravel().tolist(), label="Thickness estimate (nm)")
        fig.suptitle("Reflectance-fringe thickness estimates", fontsize=14)
        save_figure(fig, thickness_out / "thickness_maps_comparison.png")
        for index, image in result.thickness_maps_nm.items():
            fig, _ = cube.plot.map(
                image, title=f"Envelope-method thickness estimate, n={index:g}",
                cbar_label="Thickness estimate (nm)", cmap="turbo",
            )
            save_figure(fig, thickness_out / f"thickness_n{index:.1f}.png")
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "No valid thickness estimates", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        save_figure(fig, thickness_out / "thickness_maps_comparison.png")
        LOGGER.warning("No valid fringe-based thickness estimates were found")

    quality_products = (
        ("maxima_count", result.maxima_count, "Detected maxima", "viridis"),
        ("minima_count", result.minima_count, "Detected minima", "viridis"),
        ("quality_score", result.quality_score, "Heuristic thickness quality score", "magma"),
        ("confidence_code", result.confidence_code,
         "Confidence code (0 invalid, 1 low, 2 medium, 3 high)", "viridis"),
        ("fit_r_squared", result.fit_r_squared, "Fringe-order fit R-squared", "viridis"),
        ("fringe_spacing_std_inv_nm", result.fringe_spacing_std_inv_nm,
         "Robust fringe-spacing spread (nm⁻¹)", "magma"),
    )
    for key, image, label, cmap in quality_products:
        display = np.asarray(image, dtype=float).copy()
        display[~film_mask] = np.nan
        if not np.isfinite(display).any():
            continue
        fig, _ = cube.plot.map(display, title=label, cbar_label=label, cmap=cmap)
        save_figure(fig, thickness_out / f"{key}.png")

    summary_path = thickness_out / "thickness_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("assumed_refractive_index", "valid_pixel_count", "minimum_nm",
                         "median_nm", "mean_nm", "maximum_nm", "standard_deviation_nm"))
        for index, image in result.thickness_maps_nm.items():
            values = image[result.valid_mask & np.isfinite(image)]
            writer.writerow((index, values.size,
                             float(np.min(values)) if values.size else float("nan"),
                             float(np.median(values)) if values.size else float("nan"),
                             float(np.mean(values)) if values.size else float("nan"),
                             float(np.max(values)) if values.size else float("nan"),
                             float(np.std(values)) if values.size else float("nan")))

    validity_labels = {int(code): label for code, label in
                       result.metadata["validity_codes"].items()}
    with (thickness_out / "thickness_pixel_results.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_pixel", "column_pixel", "x_mm", "y_mm",
                         "maxima_count", "minima_count", "fringe_spacing_inv_nm",
                         "fringe_spacing_std_inv_nm", "optical_thickness_nm",
                         *(f"thickness_n{index:g}_nm" for index in result.thickness_maps_nm),
                         "fit_r_squared", "fit_rmse_fringe_orders",
                         "polarity_disagreement_fraction", "spacing_cv", "quality_score",
                         "confidence_code", "validity_code", "validity_status"))
        for row, col in np.argwhere(film_mask):
            code = int(result.validity_code[row, col])
            x_mm = (float(col) - float(origin_pixel_xy[0])) * X_DIRECTION * PIXEL_SIZE_MM
            y_mm = (float(origin_pixel_xy[1]) - float(row)) * Y_DIRECTION * PIXEL_SIZE_MM
            writer.writerow((row, col, x_mm, y_mm,
                             int(result.maxima_count[row, col]), int(result.minima_count[row, col]),
                             result.fringe_spacing_inv_nm[row, col],
                             result.fringe_spacing_std_inv_nm[row, col],
                             result.optical_thickness_nm[row, col],
                             *(image[row, col] for image in result.thickness_maps_nm.values()),
                             result.fit_r_squared[row, col],
                             result.fit_rmse_fringe_orders[row, col],
                             result.polarity_disagreement_fraction[row, col],
                             result.spacing_cv[row, col], result.quality_score[row, col],
                             int(result.confidence_code[row, col]), code,
                             validity_labels.get(code, "unknown")))

    selected_pixels = []
    valid_locations = np.argwhere(result.valid_mask)
    if valid_locations.size:
        optical = result.optical_thickness_nm[result.valid_mask]
        for quantile_name, quantile in (("low", 0.1), ("median", 0.5), ("high", 0.9)):
            target = float(np.quantile(optical, quantile))
            flat_index = int(np.argmin(np.abs(optical - target)))
            row, col = map(int, valid_locations[flat_index])
            if (row, col) in [(item["row"], item["column"]) for item in selected_pixels]:
                continue
            selected_pixels.append({
                "category": quantile_name,
                "row": row,
                "column": col,
                "optical_thickness_nm": float(result.optical_thickness_nm[row, col]),
            })
            detection = detect_reflectance_fringes(
                cube.wavelengths, cube.spectrum(row, col),
                wavelength_range_nm=THICKNESS_WAVELENGTH_RANGE_NM,
                smoothing_window=THICKNESS_SMOOTHING_WINDOW,
                smoothing_polyorder=THICKNESS_SMOOTHING_POLYORDER,
                prominence=THICKNESS_PROMINENCE,
                min_distance_nm=THICKNESS_MIN_DISTANCE_NM,
            )
            fig, _ = cube.plot.fringe_detection(
                detection, title=f"{quantile_name.capitalize()} thickness pixel ({row}, {col})"
            )
            save_figure(fig, thickness_out / f"fringe_diagnostic_{quantile_name}.png")

    with (thickness_out / "thickness_vs_refractive_index.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category", "row_pixel", "column_pixel", "optical_thickness_nm",
                         "assumed_refractive_index", "thickness_nm"))
        for selected in selected_pixels:
            for index, image in result.thickness_maps_nm.items():
                writer.writerow((selected["category"], selected["row"], selected["column"],
                                 selected["optical_thickness_nm"], index,
                                 image[selected["row"], selected["column"]]))
    if selected_pixels:
        fig, ax = plt.subplots(figsize=(8, 5))
        refractive_indices = list(result.thickness_maps_nm)
        for selected in selected_pixels:
            row, col = selected["row"], selected["column"]
            values = [result.thickness_maps_nm[index][row, col]
                      for index in refractive_indices]
            ax.plot(refractive_indices, values, marker="o", label=(
                f"{selected['category']} pixel ({row}, {col})"))
        ax.set(title="Thickness estimate versus assumed refractive index",
               xlabel="Assumed refractive index", ylabel="Thickness estimate (nm)")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        save_figure(fig, thickness_out / "thickness_vs_refractive_index.png")

    with (thickness_out / "thickness_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump({
            **result.metadata,
            "origin_pixel_xy": [float(origin_pixel_xy[0]), float(origin_pixel_xy[1])],
            "pixel_size_mm": PIXEL_SIZE_MM,
            "x_direction": X_DIRECTION,
            "y_direction": Y_DIRECTION,
            "selected_diagnostic_pixels": selected_pixels,
            "assumptions": [
                ("Thickness is an exploratory fringe-spacing estimate, not an independently "
                 "validated value."),
                "Refractive index is assumed constant over the selected wavelength interval.",
                "The detected same-polarity extrema are assumed to be consecutive.",
                "The bandgap is not used as a thickness input.",
            ],
        }, stream, indent=2)
    LOGGER.info("Thickness outputs saved under %s", thickness_out.resolve())
    return result


def roi_specs():
    from math import cos, radians, sin
    angle = radians(ROI_AXIS_ANGLE_DEG)
    return [
        {"label": label,
         "center_mm": (x*cos(angle) - y*sin(angle), x*sin(angle) + y*cos(angle)),
         "size_mm": ROI_SIZE_MM, "angle_deg": ROI_RECTANGLE_ANGLE_DEG}
        for label, x, y in ROI_POSITIONS_MM
    ]


def main(diagnostic_only=False):
    tauc_fit_range = resolve_tauc_fit_range()
    set_stage("input validation", f"Tauc window mode={TAUC_FIT_RANGE_MODE}; "
              f"configured range={tauc_fit_range if tauc_fit_range is not None else 'film-edge +/- fraction'}")
    if not HDR_FILE.exists():
        raise FileNotFoundError(HDR_FILE)
    sample = SAMPLE_NAME or HDR_FILE.stem
    output = OUTPUT_ROOT / sample
    output.mkdir(parents=True, exist_ok=True)

    set_stage("ENVI loading", f"Loading {HDR_FILE}")
    raw_cube = hs.load(HDR_FILE)
    scale_factor = float(raw_cube.metadata.get(
        "reflectance scale factor", REFLECTANCE_SCALE_FACTOR
    ))
    calibrated = raw_cube.preprocess.scale_intensity(scale_factor)
    if ROTATE_180:
        calibrated = calibrated.preprocess.rotate(180)
    cube = calibrated.preprocess.crop_bands(*WAVELENGTH_RANGE_NM)
    LOGGER.info("Loaded cube: %s x %s pixels, %s bands; wavelengths %.2f to %.2f nm; "
                "reflectance scale factor %.6g",
                cube.lines, cube.samples, cube.bands,
                min(cube.wavelengths), max(cube.wavelengths), scale_factor)

    configured_rois = roi_specs()
    mask_mode = FILM_MASK_MODE.strip().lower()
    if mask_mode == "manual":
        mask_path = Path(ROI_MASK_FILE) if ROI_MASK_FILE is not None else output / "film_roi_mask.npz"
        set_stage("manual film mask", f"Opening RGB mask selector; saved ROI: {mask_path}")
        rgb_image, _ = make_rgb_image(cube, stretch=True, percentiles=(1, 99))
        circle = select_roi_mask(
            rgb_image, save_path=mask_path, force_new=FORCE_NEW_ROI,
            source_id=str(HDR_FILE.resolve()),
        )
        if circle is None:
            raise RuntimeError("Manual film mask selection was cancelled; analysis stopped.")
        LOGGER.info("Accepted %s film mask with %s included pixels; centroid=(%.2f, %.2f) px",
                    circle.source, f"{circle.area_pixels:,}", *circle.center_xy)
        mask_area = circle.area_pixels
    elif mask_mode == "auto_circle":
        set_stage("film boundary detection", "Detecting circular film boundary from RGB reference")
        circle_cube = cube.preprocess.crop_bands(*CIRCLE_REFERENCE_RANGE_NM)
        circle = circle_cube.spatial.detect_circle(
            reference="rgb", polarity="bright",
            min_area_fraction=0.08, max_area_fraction=0.90,
            closing_iterations=2,
        )
        mask_area = circle.area_pixels
    else:
        raise ValueError("FILM_MASK_MODE must be 'manual' or 'auto_circle'")
    origin = circle.center_xy if ORIGIN_PIXEL_XY is None else ORIGIN_PIXEL_XY
    configured_rois = roi_specs()
    diagnostic, _ = cube.plot.roi_overlay(
        circle, configured_rois, pixel_size_mm=PIXEL_SIZE_MM,
        origin_pixel_xy=origin, x_direction=X_DIRECTION,
        y_direction=Y_DIRECTION,
    )
    save_figure(diagnostic, output / "roi_geometry_diagnostic.png")
    LOGGER.info("Film mask mode=%s; center=(%.1f, %.1f) px; area=%s pixels; "
                "ROI diagnostic=%s",
                mask_mode, *circle.center_xy, f"{mask_area:,}",
                output / "roi_geometry_diagnostic.png")
    if diagnostic_only:
        LOGGER.info("Diagnostic-only run complete: %s", output.resolve())
        return

    # Keep the geometric film boundary separate from finite-spectrum validity.
    with (output / "circle_geometry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mask_mode", "center_x_pixel", "center_y_pixel", "radius_pixel",
                         "area_pixels", "threshold", "roi_mask_file"))
        writer.writerow((mask_mode, *circle.center_xy, circle.radius, mask_area,
                         circle.threshold, str(circle.path or "")))

    # Resolve the map window once. ROI fits use this same initial range so
    # manual and automatic runs share an identical starting interval.
    set_stage("pixelwise bandgap analysis", "Computing film-wide bandgap fit window and pixelwise map")
    bandgap = bandgap_from_cube(
        cube, method="reflection", transition=TAUC_TRANSITION,
        fit_range_eV=tauc_fit_range, mask=circle.mask,
        edge_window_fraction=TAUC_EDGE_WINDOW_FRACTION,
        edge_search_range_eV=TAUC_EDGE_SEARCH_RANGE_EV,
        max_midpoint_shift_eV=TAUC_MAX_MIDPOINT_SHIFT_EV,
        midpoint_step_eV=TAUC_MIDPOINT_STEP_EV,
        min_step_eV=TAUC_MIN_STEP_EV, min_points=TAUC_MIN_POINTS,
        bandgap_bounds_eV=TAUC_BANDGAP_BOUNDS_EV,
        minimum_r_squared=TAUC_MINIMUM_R_SQUARED,
        progress_callback=log_bandgap_progress,
    )
    resolved_fit_range = bandgap.metadata["fit_range_eV"]
    if bandgap.metadata["detected_edge_eV"] is None:
        LOGGER.info("Shared initial fit range=(%.4f, %.4f) eV (manual)",
                    *resolved_fit_range)
    else:
        LOGGER.info("Shared initial fit range=(%.4f, %.4f) eV from film edge %.4f eV",
                    *resolved_fit_range, bandgap.metadata["detected_edge_eV"])

    # Base visual products from HyperspectralSpy's plotting interface.
    set_stage("visualization", "Saving calibrated RGB and reference-band images")
    rgb, _ = cube.plot.rgb(stretch=True, percentiles=(1, 99), title="Calibrated film RGB")
    save_figure(rgb, output / "sample_rgb.png")
    band_index = min(range(cube.bands), key=lambda i: abs(cube.wavelengths[i] - 650.0))
    reference_fig, _ = cube.plot.band(
        band_index, cmap="gray", title=f"Circle reference ({cube.wavelengths[band_index]:.1f} nm)"
    )
    save_figure(reference_fig, output / "reference_band.png")

    # Physical-coordinate ROI extraction uses the same convention as the
    # package's ROI overlay: x right, y up, row increasing down.
    set_stage("ROI extraction", f"Extracting {len(configured_rois)} configured physical-coordinate ROIs")
    roi_results = []
    for spec in configured_rois:
        try:
            result = cube.spatial.roi(
                center=spec["center_mm"], size=spec["size_mm"],
                angle_deg=spec["angle_deg"], label=spec["label"],
                film_mask=circle.mask, coordinates="physical",
                pixel_size_mm=PIXEL_SIZE_MM, origin_pixel_xy=origin,
                x_direction=X_DIRECTION, y_direction=Y_DIRECTION,
            )
        except ValueError as exc:
            LOGGER.warning("Skipping ROI %s: %s", spec["label"], exc)
            continue
        roi_results.append(result)

    if not roi_results:
        raise RuntimeError("No configured ROI contained valid film pixels.")
    LOGGER.info("Extracted %s/%s ROIs", len(roi_results), len(configured_rois))
    roi_labels = [item.label for item in roi_results]
    roi_spectra = [item.mean_spectrum for item in roi_results]
    roi_out = output / "roi_spectra"
    roi_out.mkdir(exist_ok=True)
    write_spectra_csv(roi_out / "roi_mean_spectra.csv", cube.wavelengths,
                      roi_spectra, roi_labels)
    roi_fig, _ = cube.plot.spectra(
        cube.wavelengths, roi_spectra, roi_labels,
        title="ROI mean reflectance spectra", ylabel="Reflectance",
    )
    save_figure(roi_fig, roi_out / "roi_mean_spectra.png")
    with (roi_out / "roi_metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("label", "center_x_mm", "center_y_mm", "valid_pixels",
                         "length_mm", "width_mm", "angle_deg"))
        for item in roi_results:
            writer.writerow((item.label, *item.center, item.pixel_count,
                             *item.size, item.angle_deg))

    # Save pseudo-absorbance for every ROI, followed by the same fixed-width
    # midpoint-refinement fit used in the previous complete analysis.
    energy_order = sorted(range(cube.bands), key=lambda i: 1239.841984/cube.wavelengths[i])
    photon_energy = [1239.841984/cube.wavelengths[i] for i in energy_order]
    roi_pseudo_absorbance = [
        reflectance_to_pseudo_absorbance(item.mean_spectrum)[energy_order]
        for item in roi_results
    ]
    pseudo_out = output / "pseudo_absorbance"
    pseudo_out.mkdir(exist_ok=True)
    write_spectra_csv(pseudo_out / "roi_pseudo_absorbance.csv", photon_energy,
                      roi_pseudo_absorbance, roi_labels)
    pseudo_fig, _ = cube.plot.spectra(
        photon_energy, roi_pseudo_absorbance, roi_labels,
        title="ROI pseudo-absorbance spectra", ylabel="−log10(reflectance)",
    )
    save_figure(pseudo_fig, pseudo_out / "roi_pseudo_absorbance.png")

    fit_out = output / "roi_tauc_fitting"
    fit_out.mkdir(exist_ok=True)
    fit_summary_rows, candidate_rows, all_slope_rows = [], [], []
    set_stage("ROI Tauc fitting", f"Fitting {len(roi_results)} ROI spectra")
    for label, quantity in zip(roi_labels, roi_pseudo_absorbance):
        fit_result = optimize_tauc_spectrum(
            photon_energy, quantity, transition=TAUC_TRANSITION,
            initial_fit_range_eV=resolved_fit_range,
            edge_window_fraction=TAUC_EDGE_WINDOW_FRACTION,
            maximum_midpoint_shift_eV=TAUC_MAX_MIDPOINT_SHIFT_EV,
            midpoint_step_eV=TAUC_MIDPOINT_STEP_EV,
            minimum_step_eV=TAUC_MIN_STEP_EV, minimum_points=TAUC_MIN_POINTS,
            bandgap_bounds_eV=TAUC_BANDGAP_BOUNDS_EV,
            minimum_r_squared=TAUC_MINIMUM_R_SQUARED,
            edge_search_range_eV=TAUC_EDGE_SEARCH_RANGE_EV,
            stability_tolerance_eV=0.12,
        )
        initial, best = fit_result["initial_fit"], fit_result["best_fit"]
        fit_summary_rows.append({
            "roi": label, "transition": TAUC_TRANSITION,
            "fit_range_mode": TAUC_FIT_RANGE_MODE,
            "initial_fit_min_eV": fit_result["initial_range_eV"][0],
            "initial_fit_max_eV": fit_result["initial_range_eV"][1],
            "initial_r_squared": initial["r_squared"],
            "initial_bandgap_eV": initial["bandgap_eV"],
            "refined_fit_min_eV": fit_result["best_range_eV"][0],
            "refined_fit_max_eV": fit_result["best_range_eV"][1],
            "refined_r_squared": best["r_squared"],
            "refined_rmse": best["rmse"],
            "refined_bandgap_eV": best["bandgap_eV"],
            "refined_slope": best["slope"],
            "midpoint_shift_eV": fit_result["midpoint_shift_eV"],
            "midpoint_iterations": fit_result["midpoint_iterations"],
            "tested_candidate_windows": len(fit_result["candidates"]),
            "search_moved": fit_result["search_moved"],
            "refined_physical_fit": best["physical_fit"],
            "best_fit_accepted": fit_result["best_fit_accepted"],
            "fit_points": best["n_points"],
            "detected_edge_eV": fit_result["detected_edge_eV"],
            "shared_initial_edge_eV": bandgap.metadata["detected_edge_eV"],
            "edge_window_fraction": fit_result["edge_window_fraction"],
            "local_bandgap_span_eV": fit_result["local_bandgap_span_eV"],
            "stability_verified": fit_result["stability_verified"],
            "stability_pass": fit_result["stability_pass"],
            "adjusted_r_squared": best["adjusted_r_squared"],
            "huber_rmse": best["huber_rmse"],
            "residual_trend": best["residual_trend"],
            "best_slope_variation_fraction": fit_result["best_slope_sensitivity"]["slope_variation_fraction"],
            "best_slope_variation_r_squared": fit_result["best_slope_sensitivity"]["r_squared"],
            "slope_variation_delta_r_squared": fit_result["best_slope_sensitivity"]["delta_r_squared"],
            "slope_variation_improved_r_squared": fit_result["slope_variation_improved_r_squared"],
        })
        candidate_rows.extend({"roi": label, "transition": TAUC_TRANSITION, **row}
                              for row in fit_result["candidates"])
        all_slope_rows.extend({"roi": label, "transition": TAUC_TRANSITION, **row}
                              for row in fit_result["slope_sensitivity"])
        LOGGER.info("ROI %s: Eg=%s eV, slope=%s, R2=%s, shift=%+.4f eV, "
                    "physical=%s, accepted=%s, span=%s eV (%s), "
                    "search steps=%s, fit windows tested=%s",
                    label,
                    f"{best['bandgap_eV']:.4f}" if math.isfinite(best["bandgap_eV"]) else "NaN",
                    f"{best['slope']:.4g}" if math.isfinite(best["slope"]) else "NaN",
                    f"{best['r_squared']:.4f}" if math.isfinite(best["r_squared"]) else "NaN",
                    fit_result["midpoint_shift_eV"], best["physical_fit"],
                    fit_result["best_fit_accepted"],
                    f"{fit_result['local_bandgap_span_eV']:.4f}"
                    if math.isfinite(fit_result["local_bandgap_span_eV"]) else "NaN",
                    "verified" if fit_result["stability_verified"] else "unverified",
                    fit_result["midpoint_iterations"],
                    len(fit_result["candidates"]))
        fit_fig, _ = cube.plot.tauc_fit(
            photon_energy, quantity, TAUC_TRANSITION, fit_result, label=label,
        )
        save_figure(fit_fig, fit_out / f"{label}_tauc_fit.png")
    write_dicts_csv(fit_out / "roi_tauc_fit_summary.csv", fit_summary_rows)
    write_dicts_csv(fit_out / "roi_tauc_fit_candidates.csv", candidate_rows)
    write_dicts_csv(fit_out / "roi_tauc_slope_sensitivity.csv", all_slope_rows)
    accepted_rois = sum(bool(row["best_fit_accepted"]) for row in fit_summary_rows)
    LOGGER.info("ROI fit acceptance: %s/%s (R-squared threshold=%.3f)",
                accepted_rois, len(fit_summary_rows), TAUC_MINIMUM_R_SQUARED)

    # PCA uses the package's mask-aware fit; outside-film scores remain NaN.
    set_stage("PCA", f"Computing {PCA_COMPONENTS} mask-aware principal components")
    pca_cube, pca_model = cube.analysis.pca(
        n_components=PCA_COMPONENTS, mask=circle.mask, random_state=42
    )
    pca_out = output / "pca"
    pca_out.mkdir(exist_ok=True)
    for component in range(min(3, PCA_COMPONENTS)):
        fig, _ = pca_cube.plot.map(
            pca_cube.band(component), title=f"PCA score PC{component + 1}",
            cbar_label=f"PC{component + 1} score", cmap="coolwarm",
        )
        save_figure(fig, pca_out / f"PC{component + 1}_score.png")
    with (pca_out / "pca_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("component", "explained_variance_ratio", "cumulative_variance"))
        cumulative = 0.0
        for i, value in enumerate(pca_model.explained_variance_ratio_, start=1):
            cumulative += float(value)
            writer.writerow((i, float(value), cumulative))
    with (pca_out / "pca_loadings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("wavelength_nm", *(f"PC{i+1}" for i in range(PCA_COMPONENTS))))
        for band, wavelength in enumerate(cube.wavelengths):
            writer.writerow((float(wavelength), *(float(pca_model.components_[i, band])
                                                    for i in range(PCA_COMPONENTS))))

    # Derivatives and clustering are package analysis methods.
    set_stage("spectral derivatives", "Computing first- and second-order ROI derivatives")
    derivative_out = output / "derivatives"
    derivative_out.mkdir(exist_ok=True)
    for order in (1, 2):
        derivative_cube = cube.analysis.derivative(order=order)
        roi_derivatives = [
            derivative_cube.spatial.roi(
                center=item.center, size=item.size, angle_deg=item.angle_deg,
                label=item.label, film_mask=circle.mask, coordinates="physical",
                pixel_size_mm=PIXEL_SIZE_MM, origin_pixel_xy=origin,
                x_direction=X_DIRECTION, y_direction=Y_DIRECTION,
            ).mean_spectrum
            for item in roi_results
        ]
        write_spectra_csv(derivative_out / f"roi_derivative_order_{order}.csv",
                           cube.wavelengths, roi_derivatives, roi_labels)
        derivative_fig, _ = cube.plot.spectra(
            cube.wavelengths, roi_derivatives, roi_labels,
            title=f"ROI derivative spectra, order {order}",
            ylabel="dR/dλ" if order == 1 else "d²R/dλ²",
        )
        save_figure(derivative_fig, derivative_out / f"roi_derivative_order_{order}.png")

    set_stage("clustering", f"Running MiniBatch K-means for k={CLUSTER_COUNTS}")
    cluster_out = output / "clustering"
    cluster_out.mkdir(exist_ok=True)
    with (cluster_out / "cluster_populations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("k", "cluster", "pixel_count", "percentage_of_film"))
        for k in CLUSTER_COUNTS:
            LOGGER.info("Clustering film pixels with k=%s", k)
            labels_cube, _ = cube.analysis.minibatch_kmeans(
                n_clusters=k, mask=circle.mask, batch_size=CLUSTER_BATCH_SIZE,
                random_state=CLUSTER_RANDOM_STATE, n_init=CLUSTER_N_INIT,
            )
            label_image = labels_cube.band(0)
            fig, _ = cube.plot.map(label_image, title=f"MiniBatch K-means, k={k}",
                                   cbar_label="Cluster", cmap="tab10")
            save_figure(fig, cluster_out / f"kmeans_k{k}.png")
            for cluster_id in range(k):
                count = sum(1 for row in label_image for value in row if int(value) == cluster_id)
                writer.writerow((k, cluster_id, count,
                100.0 * count / mask_area))

    # The package returns maps and fit diagnostics. Reflection yields a
    # pseudo-bandgap; it is not an absorption-coefficient measurement.
    set_stage("bandgap map products", "Saving pixelwise pseudo-bandgap and fit-quality maps")
    LOGGER.info("Pixelwise midpoint search completed in %s iterations",
                bandgap.metadata["midpoint_iterations"])
    bandgap_out = output / "bandgap"
    bandgap_out.mkdir(exist_ok=True)
    for key, image, label, cmap in (
        ("pseudo_bandgap_eV", bandgap.bandgap_eV, "Pseudo-bandgap (eV)", "turbo"),
        ("r_squared", bandgap.r_squared, "Tauc fit R-squared", "viridis"),
        ("fit_midpoint_eV", bandgap.midpoint_eV, "Fit midpoint (eV)", "plasma"),
    ):
        fig, _ = cube.plot.map(image, title=label, cbar_label=label, cmap=cmap)
        save_figure(fig, bandgap_out / f"{key}.png")

    accepted_values = [float(value) for row in bandgap.bandgap_eV for value in row
                       if math.isfinite(float(value))]
    distribution_fig, _ = cube.plot.distribution(
        accepted_values,
        title="Valid pixelwise pseudo-bandgap distribution",
        xlabel="Pseudo-bandgap (eV)",
        ylabel="Probability density (eV⁻¹)",
    )
    save_figure(distribution_fig, bandgap_out / "pseudo_bandgap_distribution.png")
    with (bandgap_out / "pseudo_bandgap_distribution.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("bandgap_bin_center_eV", "probability_density_per_eV", "pixel_count"))
        if accepted_values:
            centers, density, counts = distribution_histogram(accepted_values)
            writer.writerows(zip(centers, density, counts))
    LOGGER.info("Pixelwise fit acceptance: %s/%s film pixels (%.2f%%)",
                f"{len(accepted_values):,}", f"{mask_area:,}",
                100.0*len(accepted_values)/mask_area if mask_area else 0.0)
    with (bandgap_out / "bandgap_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("transition", "fit_range_mode", "detected_edge_eV", "fit_min_eV", "fit_max_eV",
                         "edge_window_fraction", "midpoint_iterations", "accepted_pixels", "minimum_eV",
                         "median_proxy_eV", "maximum_eV", "interpretation"))
        ordered = sorted(accepted_values)
        median = ordered[len(ordered)//2] if ordered else float("nan")
        fit_lo, fit_hi = bandgap.metadata["fit_range_eV"]
        writer.writerow((TAUC_TRANSITION, TAUC_FIT_RANGE_MODE,
                         bandgap.metadata["detected_edge_eV"], fit_lo, fit_hi,
                         TAUC_EDGE_WINDOW_FRACTION,
                         bandgap.metadata["midpoint_iterations"], len(ordered),
                         min(ordered) if ordered else float("nan"), median,
                         max(ordered) if ordered else float("nan"),
                         "pseudo-bandgap from -log10(reflectance)"))

    thickness_result = None
    if THICKNESS_MAPPING_ENABLED:
        thickness_result = run_thickness_mapping(cube, circle.mask, origin, output)
    else:
        LOGGER.info("Thickness mapping is disabled (THICKNESS_MAPPING_ENABLED=False)")

    with (output / "analysis_settings.txt").open("w", encoding="utf-8") as stream:
        for key, value in sorted(globals().copy().items()):
            if key.isupper():
                stream.write(f"{key} = {value!r}\n")
        stream.write(f"resolved_reflectance_scale_factor = {scale_factor!r}\n")
        stream.write(f"resolved_tauc_fit_range_eV = {resolved_fit_range!r}\n")
        stream.write(f"resolved_tauc_edge_eV = {bandgap.metadata['detected_edge_eV']!r}\n")
        thickness_valid_count = (
            thickness_result.metadata["valid_pixels"] if thickness_result else "not run"
        )
        stream.write(f"resolved_thickness_valid_pixels = {thickness_valid_count}\n")
    set_stage("complete", f"Analysis complete; outputs saved under {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="Save the circle/mask/ROI image and stop.")
    try:
        main(diagnostic_only=parser.parse_args().diagnostic_only)
    except Exception:
        LOGGER.exception("Analysis failed during stage: %s", CURRENT_STAGE)
        raise
