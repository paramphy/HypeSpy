"""CuS-ZnS reflectance analysis using HyperspectralSpy APIs.

The script imports HyperspectralSpy plus Python's standard library only.
Plot objects are saved through the plotting API returned by HyperspectralSpy.
Edit the constants below to change the sample or analysis settings.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import hyperspectralspy as hs
from hyperspectralspy.analysis import (bandgap_from_cube, optimize_tauc_spectrum,
                                       reflectance_to_pseudo_absorbance)
from hyperspectralspy.visualization import close_figure


# ----------------------------- User settings -----------------------------
HDR_FILE = Path("data/Combi-cuzn4-5min-specular.hdr")
OUTPUT_ROOT = Path("results_new")
SAMPLE_NAME = None  # None uses the ENVI header name.
REFLECTANCE_SCALE_FACTOR = 10000.0
ROTATE_180 = True
WAVELENGTH_RANGE_NM = (300.0, 1000.0)
CIRCLE_REFERENCE_RANGE_NM = (450.0, 850.0)
PIXEL_SIZE_MM = 0.06666666666666667  # ENVI header: 6.6667e-5 m.
ORIGIN_PIXEL_XY = None  # None uses detected circle center.
X_DIRECTION = 1
Y_DIRECTION = 1
ROI_SIZE_MM = (20.0, 2.0)
ROI_AXIS_ANGLE_DEG = 45.0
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
TAUC_MANUAL_FIT_RANGE_EV = (2.5, 2.9)
TAUC_EDGE_WINDOW_FRACTION = 0.30
TAUC_EDGE_SEARCH_RANGE_EV = (2, 3.3)  # Tauc edge search interval, not a fit window.
TAUC_MAX_MIDPOINT_SHIFT_EV = 0.50
TAUC_MIDPOINT_STEP_EV = 0.01
TAUC_MIN_STEP_EV = 0.0125
TAUC_MIN_POINTS = 6
TAUC_BANDGAP_BOUNDS_EV = (2, 3.1)
TAUC_MINIMUM_R_SQUARED = 0.90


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
    print(f"Tauc fit window mode={TAUC_FIT_RANGE_MODE}; "
          f"range={tauc_fit_range if tauc_fit_range is not None else 'detected edge ± fraction'}",
          flush=True)
    if not HDR_FILE.exists():
        raise FileNotFoundError(HDR_FILE)
    sample = SAMPLE_NAME or HDR_FILE.stem
    output = OUTPUT_ROOT / sample
    output.mkdir(parents=True, exist_ok=True)

    print(f"Loading {HDR_FILE}", flush=True)
    raw_cube = hs.load(HDR_FILE)
    scale_factor = float(raw_cube.metadata.get(
        "reflectance scale factor", REFLECTANCE_SCALE_FACTOR
    ))
    calibrated = raw_cube.preprocess.scale_intensity(scale_factor)
    if ROTATE_180:
        calibrated = calibrated.preprocess.rotate(180)
    cube = calibrated.preprocess.crop_bands(*WAVELENGTH_RANGE_NM)

    circle_cube = cube.preprocess.crop_bands(*CIRCLE_REFERENCE_RANGE_NM)
    circle = circle_cube.spatial.detect_circle(
        reference="rgb", polarity="bright",
        min_area_fraction=0.08, max_area_fraction=0.90,
        closing_iterations=2,
    )
    origin = ORIGIN_PIXEL_XY or circle.center_xy
    configured_rois = roi_specs()
    diagnostic, _ = cube.plot.roi_overlay(
        circle, configured_rois, pixel_size_mm=PIXEL_SIZE_MM,
        origin_pixel_xy=origin, x_direction=X_DIRECTION,
        y_direction=Y_DIRECTION,
    )
    save_figure(diagnostic, output / "roi_geometry_diagnostic.png")
    print(
        f"Circle center={circle.center_xy}, radius={circle.radius:.1f} px; "
        f"mask pixels={circle.area_pixels:,}; ROI diagnostic saved.",
        flush=True,
    )
    if diagnostic_only:
        return

    # Keep the geometric film boundary separate from finite-spectrum validity.
    with (output / "circle_geometry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("center_x_pixel", "center_y_pixel", "radius_pixel",
                         "area_pixels", "threshold"))
        writer.writerow((*circle.center_xy, circle.radius, circle.area_pixels, circle.threshold))

    # Base visual products from HyperspectralSpy's plotting interface.
    rgb, _ = cube.plot.rgb(stretch=True, percentiles=(1, 99), title="Calibrated film RGB")
    save_figure(rgb, output / "sample_rgb.png")
    band_index = min(range(cube.bands), key=lambda i: abs(cube.wavelengths[i] - 650.0))
    reference_fig, _ = cube.plot.band(
        band_index, cmap="gray", title=f"Circle reference ({cube.wavelengths[band_index]:.1f} nm)"
    )
    save_figure(reference_fig, output / "reference_band.png")

    # Physical-coordinate ROI extraction uses the same convention as the
    # package's ROI overlay: x right, y up, row increasing down.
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
            print(f"Skipping {spec['label']}: {exc}", flush=True)
            continue
        roi_results.append(result)

    if not roi_results:
        raise RuntimeError("No configured ROI contained valid film pixels.")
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
    for label, quantity in zip(roi_labels, roi_pseudo_absorbance):
        fit_result = optimize_tauc_spectrum(
            photon_energy, quantity, transition=TAUC_TRANSITION,
            initial_fit_range_eV=tauc_fit_range,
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
            "search_moved": fit_result["search_moved"],
            "best_fit_accepted": fit_result["best_fit_accepted"],
            "fit_points": best["n_points"],
            "detected_edge_eV": fit_result["detected_edge_eV"],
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
        fit_fig, _ = cube.plot.tauc_fit(
            photon_energy, quantity, TAUC_TRANSITION, fit_result, label=label,
        )
        save_figure(fit_fig, fit_out / f"{label}_tauc_fit.png")
    write_dicts_csv(fit_out / "roi_tauc_fit_summary.csv", fit_summary_rows)
    write_dicts_csv(fit_out / "roi_tauc_fit_candidates.csv", candidate_rows)
    write_dicts_csv(fit_out / "roi_tauc_slope_sensitivity.csv", all_slope_rows)

    # PCA uses the package's mask-aware fit; outside-film scores remain NaN.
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

    cluster_out = output / "clustering"
    cluster_out.mkdir(exist_ok=True)
    with (cluster_out / "cluster_populations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("k", "cluster", "pixel_count", "percentage_of_film"))
        for k in CLUSTER_COUNTS:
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
                                 100.0 * count / circle.area_pixels))

    # The package returns maps and fit diagnostics. Reflection yields a
    # pseudo-bandgap; it is not an absorption-coefficient measurement.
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
    )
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
    with (bandgap_out / "bandgap_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("transition", "fit_range_mode", "detected_edge_eV", "fit_min_eV", "fit_max_eV",
                         "edge_window_fraction", "accepted_pixels", "minimum_eV",
                         "median_proxy_eV", "maximum_eV", "interpretation"))
        ordered = sorted(accepted_values)
        median = ordered[len(ordered)//2] if ordered else float("nan")
        fit_lo, fit_hi = bandgap.metadata["fit_range_eV"]
        writer.writerow((TAUC_TRANSITION, TAUC_FIT_RANGE_MODE,
                         bandgap.metadata["detected_edge_eV"], fit_lo, fit_hi,
                         TAUC_EDGE_WINDOW_FRACTION, len(ordered),
                         min(ordered) if ordered else float("nan"), median,
                         max(ordered) if ordered else float("nan"),
                         "pseudo-bandgap from -log10(reflectance)"))

    with (output / "analysis_settings.txt").open("w", encoding="utf-8") as stream:
        for key, value in sorted(globals().copy().items()):
            if key.isupper():
                stream.write(f"{key} = {value!r}\n")
        stream.write(f"resolved_reflectance_scale_factor = {scale_factor!r}\n")
    print(f"Analysis complete: {output.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="Save the circle/mask/ROI image and stop.")
    main(diagnostic_only=parser.parse_args().diagnostic_only)
