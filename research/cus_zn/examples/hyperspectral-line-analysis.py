from pathlib import Path
import re
import csv
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import yaml
from hyperspectralspy.io import ENVIReader
from hyperspectralspy import HyperspectralCube


CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.yaml"


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_config(path):
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_pixel_size_mm(hdr_path, unit):
    """Read ENVI's scalar 'pixel size' field and convert it to mm."""
    text = hdr_path.read_text(encoding="utf-8")
    match = re.search(
        r"^\s*pixel size\s*=\s*([0-9.eE+-]+)",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if not match:
        raise ValueError(
            "Could not find 'pixel size' in HDR. Set "
            "spatial_calibration.pixel_size_mm in the YAML."
        )

    value = float(match.group(1))
    factors = {"m": 1000.0, "mm": 1.0, "um": 0.001, "µm": 0.001}
    unit = unit.lower()
    if unit not in factors:
        raise ValueError("pixel_size_unit must be m, mm, or um.")
    return value * factors[unit]



def read_reflectance_scale_factor(hdr_path):
    """
    Read the ENVI reflectance scale factor from the HDR file.

    ENVI commonly stores integer-scaled reflectance as:
        reflectance = stored_value / reflectance_scale_factor
    """
    text = hdr_path.read_text(encoding="utf-8", errors="replace")
    patterns = [
        r"^\s*reflectance\s+scale\s+factor\s*=\s*([0-9.eE+-]+)",
        r"^\s*reflectance_scale_factor\s*=\s*([0-9.eE+-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            factor = float(match.group(1))
            if not np.isfinite(factor) or factor <= 0:
                raise ValueError(
                    f"Invalid reflectance scale factor in HDR: {match.group(1)}"
                )
            return factor

    raise ValueError(
        "Could not find 'reflectance scale factor' in the HDR file. "
        "Check the exact HDR metadata key before applying scaling."
    )




def make_rgb_composite(data, wavelengths, film_mask, rgb_cfg):
    """Create a display RGB composite from the nearest measured bands."""
    targets = {
        "red": float(rgb_cfg["red_wavelength_nm"]),
        "green": float(rgb_cfg["green_wavelength_nm"]),
        "blue": float(rgb_cfg["blue_wavelength_nm"]),
    }
    wavelengths = np.asarray(wavelengths, dtype=float)
    low_pct = float(rgb_cfg.get("stretch_percentile_low", 1.0))
    high_pct = float(rgb_cfg.get("stretch_percentile_high", 99.0))
    if not (0 <= low_pct < high_pct <= 100):
        raise ValueError("RGB stretch percentiles must satisfy 0 <= low < high <= 100.")

    channels = []
    selected_bands = {}
    for name in ("red", "green", "blue"):
        band_index = int(np.argmin(np.abs(wavelengths - targets[name])))
        actual_wavelength = float(wavelengths[band_index])
        selected_bands[name] = actual_wavelength
        band = np.asarray(data[:, :, band_index], dtype=np.float32)
        valid = band[film_mask & np.isfinite(band)]
        if valid.size == 0:
            raise ValueError(f"No finite pixels available for RGB {name} channel.")
        vmin, vmax = np.percentile(valid, [low_pct, high_pct])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            normalized = np.zeros_like(band, dtype=np.float32)
        else:
            normalized = np.clip((band - vmin) / (vmax - vmin), 0.0, 1.0)
        normalized[~film_mask] = 0.0
        normalized[~np.isfinite(normalized)] = 0.0
        channels.append(normalized)
    return np.stack(channels, axis=-1), selected_bands

def circular_mask(shape, center_xy, radius_px):
    height, width = shape
    cx, cy = center_xy
    y, x = np.ogrid[:height, :width]
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius_px ** 2


def rotate_xy(x, y, angle_deg):
    """Rotate physical XY coordinates anticlockwise about the origin."""
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    return x * c - y * s, x * s + y * c


def safe_label(label):
    return str(label).strip()


def position_label(index, point, label_key="label"):
    if label_key in point:
        return safe_label(point[label_key])
    return f"L{index:02d}"


def xy_to_pixel(x_mm, y_mm, origin_xy, pixel_mm, x_sign, y_sign):
    """
    Sample XY to image (column,row).
    Sample +X is right when x_sign=+1.
    Sample +Y is upward when y_sign=+1.
    """
    cx, cy = origin_xy
    col = cx + x_sign * x_mm / pixel_mm
    row = cy - y_sign * y_mm / pixel_mm
    return col, row


def extract_rotated_rect_mean_spectrum(
    data,
    film_mask,
    origin_xy,
    pixel_mm,
    x_sign,
    y_sign,
    center_xy_mm,
    axis_angle_deg,
    roi_x_mm,
    roi_y_mm,
    min_valid_pixels,
):
    """
    Mean spectrum inside a rectangle rotated with the measurement axis.

    roi_x_mm and roi_y_mm are dimensions in the ROI's own local frame:
      local X = across the measurement line
      local Y = along the measurement line

    The rectangle is rotated anticlockwise by axis_angle_deg in sample XY.
    Pixels outside the circular film mask are excluded.
    """
    height, width, _ = data.shape
    cx_mm, cy_mm = center_xy_mm

    center_col, center_row = xy_to_pixel(
        cx_mm, cy_mm, origin_xy, pixel_mm, x_sign, y_sign
    )

    half_x_px = roi_x_mm / (2.0 * pixel_mm)
    half_y_px = roi_y_mm / (2.0 * pixel_mm)
    pad = int(np.ceil(max(half_x_px, half_y_px))) + 2

    c0 = max(0, int(np.floor(center_col)) - pad)
    c1 = min(width, int(np.ceil(center_col)) + pad + 1)
    r0 = max(0, int(np.floor(center_row)) - pad)
    r1 = min(height, int(np.ceil(center_row)) + pad + 1)

    if c0 >= c1 or r0 >= r1:
        raise ValueError("ROI is outside the hyperspectral image.")

    rows = np.arange(r0, r1)[:, None]
    cols = np.arange(c0, c1)[None, :]

    # Convert every candidate pixel centre to sample physical coordinates.
    pixel_x = (cols - origin_xy[0]) * pixel_mm * x_sign
    pixel_y = -(rows - origin_xy[1]) * pixel_mm * y_sign

    # Relative to the rotated ROI centre.
    dx = pixel_x - cx_mm
    dy = pixel_y - cy_mm

    # Transform coordinates into the ROI-local frame by rotating -angle.
    angle = np.deg2rad(axis_angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    local_x = dx * c + dy * s
    local_y = -dx * s + dy * c

    inside_rectangle = (
        (np.abs(local_x) <= roi_x_mm / 2.0)
        & (np.abs(local_y) <= roi_y_mm / 2.0)
    )

    inside_film = film_mask[r0:r1, c0:c1]
    valid = inside_rectangle & inside_film
    n_valid = int(valid.sum())

    if n_valid < min_valid_pixels:
        raise ValueError(
            f"ROI at centre ({cx_mm:g}, {cy_mm:g}) mm contains "
            f"{n_valid} valid film pixels; minimum is {min_valid_pixels}. "
            "Check axis rotation, coordinates, ROI dimensions and film mask."
        )

    roi_block = data[r0:r1, c0:c1, :]
    mean_spectrum = np.mean(
        roi_block[valid, :].astype(np.float64),
        axis=0
    )

    return mean_spectrum, n_valid, (r0, r1, c0, c1), (
        center_col, center_row
    )


def load_composition_table(cfg):
    comp_cfg = cfg["composition"]
    if not comp_cfg["enabled"]:
        return None

    path = Path(comp_cfg["csv_file"])
    if not path.exists():
        raise FileNotFoundError(
            f"Composition CSV not found: {path}. Update composition.csv_file "
            "in the YAML, or set composition.enabled: false."
        )

    df = pd.read_csv(path, sep=comp_cfg["delimiter"])
    label_col = comp_cfg["label_column"]
    cu_col = comp_cfg["cu_fraction_column"]
    zn_col = comp_cfg["zn_fraction_column"]

    missing = [c for c in (label_col, cu_col, zn_col) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Composition CSV is missing columns: {missing}. "
            f"Available columns: {list(df.columns)}. "
            "Set the matching column names in the YAML."
        )

    out = df[[label_col, cu_col, zn_col]].copy()
    out.columns = ["position", "Cu_fraction", "Zn_fraction"]
    out["position"] = out["position"].astype(str).str.strip()
    out["Cu_fraction"] = pd.to_numeric(out["Cu_fraction"], errors="coerce")
    out["Zn_fraction"] = pd.to_numeric(out["Zn_fraction"], errors="coerce")

    if out["position"].duplicated().any():
        duplicates = out.loc[out["position"].duplicated(), "position"].tolist()
        raise ValueError(f"Duplicate composition position labels: {duplicates}")

    return out


def pearson_correlation_by_wavelength(spectra_matrix, fractions):
    """Pearson r across positions for each wavelength; NaN if undefined."""
    result = np.full(spectra_matrix.shape[1], np.nan, dtype=float)
    fractions = np.asarray(fractions, dtype=float)

    for j in range(spectra_matrix.shape[1]):
        values = spectra_matrix[:, j]
        valid = np.isfinite(values) & np.isfinite(fractions)
        if valid.sum() < 3:
            continue
        x = fractions[valid]
        y = values[valid]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        result[j] = np.corrcoef(x, y)[0, 1]
    return result


# ============================================================
# MAIN WORKFLOW
# ============================================================


def make_pseudo_tauc_data(wavelengths_nm, pseudo_absorbance):
    """Return photon energy and exploratory direct/indirect pseudo-Tauc values.

    These are not conventional Tauc quantities because pseudo-absorbance from
    specular reflectance is not an absorption coefficient (alpha).
    Non-positive pseudo-absorbance values are excluded from both transforms.
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    pseudo_absorbance = np.asarray(pseudo_absorbance, dtype=float)
    if wavelengths_nm.ndim != 1 or pseudo_absorbance.shape[-1] != wavelengths_nm.size:
        raise ValueError("Wavelength axis and pseudo-absorbance spectral axis do not match.")
    if np.any(wavelengths_nm <= 0):
        raise ValueError("Wavelengths must be positive to calculate photon energy.")

    photon_energy_ev = 1239.841984 / wavelengths_nm
    product = pseudo_absorbance * photon_energy_ev
    valid = np.isfinite(product) & (pseudo_absorbance > 0) & (product > 0)

    direct = np.full_like(product, np.nan, dtype=float)
    indirect = np.full_like(product, np.nan, dtype=float)
    direct[valid] = product[valid] ** 2
    indirect[valid] = np.sqrt(product[valid])

    # Tauc plots are conventionally displayed from low to high photon energy.
    order = np.argsort(photon_energy_ev)
    return photon_energy_ev[order], direct[..., order], indirect[..., order]


def fit_pseudo_tauc_region(energy_ev, y_values, energy_range_ev, min_points=3):
    """
    Fit y = m*E + b over a user-selected photon-energy interval.

    Returns fit diagnostics and the fitted y values over the selected points.
    The x-intercept is an exploratory pseudo-Tauc intercept, not a validated
    optical band gap for specular-reflectance data.
    """
    energy_ev = np.asarray(energy_ev, dtype=float)
    y_values = np.asarray(y_values, dtype=float)

    if energy_range_ev is None or len(energy_range_ev) != 2:
        raise ValueError("Each Tauc fitting range must contain [minimum_eV, maximum_eV].")

    e_low, e_high = map(float, energy_range_ev)
    if not np.isfinite(e_low) or not np.isfinite(e_high) or e_low >= e_high:
        raise ValueError(f"Invalid Tauc fitting interval: {energy_range_ev}")

    mask = (
        np.isfinite(energy_ev)
        & np.isfinite(y_values)
        & (energy_ev >= e_low)
        & (energy_ev <= e_high)
    )
    x_fit = energy_ev[mask]
    y_fit = y_values[mask]

    if x_fit.size < int(min_points):
        return {
            "fit_status": f"insufficient_points_{x_fit.size}",
            "n_fit_points": int(x_fit.size),
            "fit_energy_min_eV": e_low,
            "fit_energy_max_eV": e_high,
            "slope": np.nan,
            "intercept": np.nan,
            "r_squared": np.nan,
            "x_intercept_eV": np.nan,
        }, mask, np.full(x_fit.shape, np.nan)

    slope, intercept = np.polyfit(x_fit, y_fit, 1)
    predicted = slope * x_fit + intercept
    ss_res = float(np.sum((y_fit - predicted) ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    x_intercept = -intercept / slope if np.isfinite(slope) and slope != 0 else np.nan
    # A negative/zero slope or an intercept outside the fitted energy interval
    # is retained as a diagnostic, but flagged rather than silently accepted.
    status = "ok"
    if not np.isfinite(slope) or slope <= 0:
        status = "non_positive_slope"
    elif not np.isfinite(x_intercept):
        status = "invalid_x_intercept"
    elif not np.isfinite(x_intercept) or x_intercept <= 0:
        status = "non_positive_x_intercept"

    result = {
        "fit_status": status,
        "n_fit_points": int(x_fit.size),
        "fit_energy_min_eV": e_low,
        "fit_energy_max_eV": e_high,
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "x_intercept_eV": float(x_intercept),
    }
    return result, mask, predicted


def save_pseudo_tauc_plots(
    output_dir, wavelengths_nm, spectra_matrix, records_df, tauc_cfg, dpi, figure_size
):
    """Save exploratory pseudo-Tauc CSVs, plots, and optional linear-fit results."""
    if not tauc_cfg.get("enabled", False):
        print("Pseudo-Tauc analysis: disabled")
        return

    if tauc_cfg.get("input_quantity", "pseudo_absorbance") != "pseudo_absorbance":
        raise ValueError("This implementation expects input_quantity='pseudo_absorbance'.")

    # Tauc-like plots based on reflection pseudo-absorbance are exploratory only.
    energy, direct, indirect = make_pseudo_tauc_data(wavelengths_nm, spectra_matrix)
    e_min = tauc_cfg.get("photon_energy", {}).get("minimum_ev")
    e_max = tauc_cfg.get("photon_energy", {}).get("maximum_ev")
    energy_mask = np.ones(energy.shape, dtype=bool)
    if e_min is not None:
        energy_mask &= energy >= float(e_min)
    if e_max is not None:
        energy_mask &= energy <= float(e_max)
    if not np.any(energy_mask):
        raise ValueError("Configured Tauc photon-energy range contains no measured bands.")

    energy = energy[energy_mask]
    direct = direct[:, energy_mask]
    indirect = indirect[:, energy_mask]
    save_cfg = tauc_cfg.get("save", {})
    transitions = tauc_cfg.get("transitions", {})
    fit_cfg = tauc_cfg.get("fitting", {})
    fitting_enabled = bool(fit_cfg.get("enabled", False))
    min_fit_points = int(fit_cfg.get("minimum_points", 3))
    labels = records_df["position"].astype(str).tolist()

    definitions = [
        ("direct_allowed", direct, r"(A$_{pseudo}$ h$\nu$)$^2$", "direct_allowed_pseudo_tauc"),
        ("indirect_allowed", indirect, r"(A$_{pseudo}$ h$\nu$)$^{1/2}$", "indirect_allowed_pseudo_tauc"),
    ]

    for transition_key, values, y_label, stem in definitions:
        if not transitions.get(transition_key, True):
            continue

        transition_fit_cfg = fit_cfg.get(transition_key, {})
        fit_range = transition_fit_cfg.get(
            "energy_range_ev", fit_cfg.get("energy_range_ev")
        )
        fit_records = []
        fit_results = []

        for i, label in enumerate(labels):
            if fitting_enabled:
                result, fit_mask, fitted_y = fit_pseudo_tauc_region(
                    energy,
                    values[i],
                    fit_range,
                    min_points=min_fit_points,
                )
                result["position"] = label
                fit_records.append(result)
                fit_results.append((fit_mask, fitted_y))
            else:
                fit_results.append((None, None))

        if save_cfg.get("transformed_data_csv", True):
            table = {"photon_energy_eV": energy}
            for i, label in enumerate(labels):
                table[label] = values[i]
                if fitting_enabled:
                    fit_mask, fitted_y = fit_results[i]
                    fit_column = np.full(energy.shape, np.nan, dtype=float)
                    if fit_mask is not None and np.any(fit_mask):
                        fit_column[fit_mask] = fitted_y
                    table[f"{label}_linear_fit"] = fit_column
            pd.DataFrame(table).to_csv(output_dir / f"{stem}.csv", index=False)

        if fitting_enabled:
            fit_df = pd.DataFrame(fit_records)
            fit_df.to_csv(output_dir / f"{stem}_linear_fit_results.csv", index=False)

        if save_cfg.get("combined_plot", True):
            fig, ax = plt.subplots(figsize=tuple(figure_size))
            cmap = plt.get_cmap("turbo", max(len(labels), 1))
            for i, label in enumerate(labels):
                ax.plot(energy, values[i], color=cmap(i), linewidth=1.4, label=label)
                if fitting_enabled:
                    fit_mask, fitted_y = fit_results[i]
                    if fit_mask is not None and np.any(fit_mask):
                        ax.plot(
                            energy[fit_mask], fitted_y,
                            color=cmap(i), linewidth=2.2, linestyle="--"
                        )
            ax.set_xlabel("Photon energy (eV)")
            ax.set_ylabel(y_label)
            ax.set_title(f"{transition_key.replace('_', ' ').title()} pseudo-Tauc plot")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, ncol=2)
            fig.tight_layout()
            fig.savefig(output_dir / f"{stem}_combined.png", dpi=dpi, bbox_inches="tight")
            plt.close(fig)

        if save_cfg.get("individual_plots", True):
            for i, label in enumerate(labels):
                fig, ax = plt.subplots(figsize=tuple(figure_size))
                ax.plot(energy, values[i], color="black", linewidth=1.5, label="Pseudo-Tauc data")
                if fitting_enabled:
                    fit_mask, fitted_y = fit_results[i]
                    if fit_mask is not None and np.any(fit_mask):
                        ax.plot(
                            energy[fit_mask], fitted_y,
                            color="red", linewidth=2.0, linestyle="--",
                            label="Linear fit"
                        )
                        fit_row = fit_records[i]
                        if np.isfinite(fit_row["x_intercept_eV"]):
                            ax.axvline(
                                fit_row["x_intercept_eV"],
                                color="red", linewidth=1.0, linestyle=":",
                                label=f'X-intercept = {fit_row["x_intercept_eV"]:.3f} eV'
                            )
                ax.set_xlabel("Photon energy (eV)")
                ax.set_ylabel(y_label)
                ax.set_title(f"{label} – {transition_key.replace('_', ' ').title()} pseudo-Tauc plot")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(output_dir / f"{label}_{stem}.png", dpi=dpi, bbox_inches="tight")
                plt.close(fig)

    if fitting_enabled:
        print(
            "Pseudo-Tauc linear fitting: completed. Review fit_status, R², "
            "and the selected fitting intervals in the CSV results."
        )
        print(
            "Important: reported x-intercepts are exploratory pseudo-Tauc "
            "intercepts, not validated optical band gaps."
        )
    else:
        print("Pseudo-Tauc analysis: completed (linear fitting disabled).")


def main():
    cfg = load_config(CONFIG_FILE)

    # --------------------------------------------------------
    # Input and output
    # --------------------------------------------------------
    hdr_path = Path(cfg["input"]["hdr_file"])
    if not hdr_path.exists():
        raise FileNotFoundError(f"Input HDR not found: {hdr_path}")

    output_dir = Path(cfg["output"]["root_folder"]) / hdr_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load hyperspectral cube
    # --------------------------------------------------------
    cube = ENVIReader(str(hdr_path)).read()
    print("Loaded cube:", cube.data.shape)
    print(
        f"Measured wavelength range: "
        f"{cube.wavelengths.min():.2f}–{cube.wavelengths.max():.2f} nm"
    )

    # --------------------------------------------------------
    # Spatial calibration
    # --------------------------------------------------------
    cal_cfg = cfg["spatial_calibration"]
    if cal_cfg.get("pixel_size_mm") is not None:
        pixel_mm = float(cal_cfg["pixel_size_mm"])
    else:
        pixel_mm = read_pixel_size_mm(
            hdr_path, cal_cfg["pixel_size_unit"]
        )

    if pixel_mm <= 0:
        raise ValueError("Pixel size must be positive.")
    print(f"Spatial calibration: {pixel_mm:.6f} mm/pixel")

    # --------------------------------------------------------
    # Optical signal scaling and derived optical quantity
    # --------------------------------------------------------
    optical_cfg = cfg["optical_analysis"]
    optical_mode = str(optical_cfg["mode"]).strip().lower()
    if optical_mode not in ("transmission", "reflection"):
        raise ValueError("optical_analysis.mode must be 'transmission' or 'reflection'.")

    if optical_mode == "transmission":
        mode_cfg = optical_cfg["transmission"]
        input_label = "Transmittance"
        derived_label = "Absorbance"
        scale_factor = float(mode_cfg.get("scale_factor", 1.0))
        if scale_factor <= 0:
            raise ValueError("Transmission scale_factor must be positive.")
        # User confirmed that transmission values are already calibrated.
        # No reference/dark normalization is performed here.
    else:
        mode_cfg = optical_cfg["reflection"]
        input_label = "Reflectance"
        derived_label = "Pseudo-absorbance"
        scale_cfg = mode_cfg["scale_factor"]
        if scale_cfg.get("read_from_hdr", True):
            scale_factor = read_reflectance_scale_factor(hdr_path)
        else:
            scale_factor = float(scale_cfg["manual_factor"])
        if scale_factor <= 0:
            raise ValueError("Reflection scale factor must be positive.")

    signal_data = cube.data.astype(np.float32) / scale_factor
    print(f"Optical mode: {optical_mode}")
    print(f"Input quantity: {input_label}; scale factor: {scale_factor:g}")

    # A logarithm is defined only for positive values. Invalid/non-positive
    # values become NaN; values above one are not clipped.
    with np.errstate(divide="ignore", invalid="ignore"):
        derived_data = -np.log10(np.where(signal_data > 0, signal_data, np.nan))
    if optical_mode == "reflection":
        print("NOTE: Reflection output is pseudo-absorbance (-log10 R), not true absorbance.")

    # --------------------------------------------------------
    # Rotate the cube spatially
    # --------------------------------------------------------
    if cfg["rotation"]["rotate_cube_180"]:
        signal_data = np.rot90(signal_data, k=2, axes=(0, 1))
        derived_data = np.rot90(derived_data, k=2, axes=(0, 1))

    processed_cube = HyperspectralCube(
        data=signal_data,
        wavelengths=cube.wavelengths.copy(),
        metadata=cube.metadata.copy()
    )
    data = processed_cube.data
    height, width, _ = data.shape

    # --------------------------------------------------------
    # Circular film mask
    # --------------------------------------------------------
    film_cfg = cfg["film_mask"]
    film_center = tuple(film_cfg["center_pixel_xy"])
    film = circular_mask(
        (height, width),
        film_center,
        float(film_cfg["radius_pixels"])
    )

    # --------------------------------------------------------
    # Wavelength selection
    # --------------------------------------------------------
    spectral_cfg = cfg["spectral"]
    wl_min = float(spectral_cfg["wavelength_min_nm"])
    wl_max = float(spectral_cfg["wavelength_max_nm"])

    wavelengths = processed_cube.wavelengths
    band_mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)
    selected_wavelengths = wavelengths[band_mask]

    if selected_wavelengths.size < 2:
        raise ValueError(
            "At least two wavelengths must fall in the configured range."
        )

    selected_signal_data = data[:, :, band_mask]
    selected_derived_data = derived_data[:, :, band_mask]

    # Backward-compatible name used by the remainder of the original script.
    selected_data = selected_signal_data

    # --------------------------------------------------------
    # Integrated maps for original signal and derived quantity
    # --------------------------------------------------------
    integrated_map = np.trapezoid(
        selected_signal_data.astype(np.float32),
        x=selected_wavelengths,
        axis=2
    )
    integrated_map = np.where(film, integrated_map, np.nan)

    integrated_derived_map = np.trapezoid(
        selected_derived_data.astype(np.float32),
        x=selected_wavelengths,
        axis=2
    )
    integrated_derived_map = np.where(film, integrated_derived_map, np.nan)

    # Physical image extent: X right, image Y downward.
    extent = [
        0.0,
        width * pixel_mm,
        height * pixel_mm,
        0.0
    ]

    # --------------------------------------------------------
    # Integrated intensity figure
    # --------------------------------------------------------
    map_cfg = cfg["integrated_map"]
    np.save(output_dir / map_cfg["array_filename"], integrated_map)

    fig, ax = plt.subplots(figsize=tuple(map_cfg["figure_size"]))
    im = ax.imshow(
        integrated_map,
        cmap=map_cfg["colormap"],
        extent=extent,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
        vmin=map_cfg.get("color_min"),
        vmax=map_cfg.get("color_max")
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(map_cfg["colorbar_label"])
    ax.set_title(f"Integrated intensity ({wl_min:g}–{wl_max:g} nm)")
    ax.set_xlabel("X position (mm)")
    ax.set_ylabel("Y position (mm)")

    scale_cfg = map_cfg["scale_bar"]
    if scale_cfg["show"]:
        x0 = float(scale_cfg["x_start_mm"])
        y0 = height * pixel_mm - float(scale_cfg["bottom_offset_mm"])
        x1 = x0 + float(scale_cfg["length_mm"])
        ax.plot(
            [x0, x1], [y0, y0],
            color=scale_cfg["color"],
            linewidth=scale_cfg["linewidth"],
            solid_capstyle="butt"
        )
        ax.text(
            (x0 + x1) / 2,
            y0 - float(scale_cfg["text_offset_mm"]),
            f'{float(scale_cfg["length_mm"]):g} mm',
            color=scale_cfg["color"],
            ha="center",
            va="bottom",
            fontweight="bold"
        )

    xy_cfg = map_cfg["xy_marker"]
    if xy_cfg["show"]:
        ox, oy = xy_cfg["origin_axes_fraction"]
        length = xy_cfg["length_axes_fraction"]
        arrow = dict(
            arrowstyle="<|-|>",
            color=xy_cfg["color"],
            linewidth=xy_cfg["linewidth"],
            mutation_scale=14
        )
        ax.annotate(
            "", xy=(ox + length, oy), xytext=(ox, oy),
            xycoords="axes fraction", arrowprops=arrow
        )
        ax.annotate(
            "", xy=(ox, oy + length), xytext=(ox, oy),
            xycoords="axes fraction", arrowprops=arrow
        )
        ax.text(
            ox + length + 0.02, oy, "X",
            transform=ax.transAxes, color=xy_cfg["color"],
            fontsize=xy_cfg["fontsize"], va="center"
        )
        ax.text(
            ox, oy + length + 0.02, "Y",
            transform=ax.transAxes, color=xy_cfg["color"],
            fontsize=xy_cfg["fontsize"], ha="center"
        )

    fig.tight_layout()
    map_path = output_dir / map_cfg["image_filename"]
    fig.savefig(map_path, dpi=map_cfg["dpi"], bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------
    # Save a display RGB composite of the sample
    # --------------------------------------------------------
    rgb_cfg = cfg.get("rgb_image", {})
    rgb_path = None
    if rgb_cfg.get("save", True):
        rgb_image, rgb_bands = make_rgb_composite(
            data=data, wavelengths=wavelengths, film_mask=film, rgb_cfg=rgb_cfg
        )
        rgb_path = output_dir / rgb_cfg.get("filename", "sample_rgb.png")
        plt.imsave(rgb_path, rgb_image)
        print("Saved RGB sample image:", rgb_path.name)
        print("RGB bands (nearest measured):", ", ".join(
            f"{name}={wl:.2f} nm" for name, wl in rgb_bands.items()
        ))

    # Derived integrated map (absorbance or pseudo-absorbance).
    derived_map_cfg = cfg["optical_analysis"]["derived_map"]
    np.save(output_dir / derived_map_cfg["array_filename"], integrated_derived_map)
    fig, ax = plt.subplots(figsize=tuple(map_cfg["figure_size"]))
    im = ax.imshow(
        integrated_derived_map,
        cmap=derived_map_cfg.get("colormap", map_cfg["colormap"]),
        extent=extent,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
        vmin=derived_map_cfg.get("color_min"),
        vmax=derived_map_cfg.get("color_max")
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(derived_map_cfg["colorbar_label"])
    ax.set_title(f"Integrated {derived_label.lower()} ({wl_min:g}–{wl_max:g} nm)")
    ax.set_xlabel("X position (mm)")
    ax.set_ylabel("Y position (mm)")
    fig.tight_layout()
    derived_map_path = output_dir / derived_map_cfg["image_filename"]
    fig.savefig(derived_map_path, dpi=map_cfg["dpi"], bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------
    # Composition-map and measurement-axis rotations
    # --------------------------------------------------------
    # Composition-map coordinates in the earlier workflow are already
    # expressed after the map's 90-degree clockwise transform:
    # Xnew = Yold, Ynew = -Xold.
    #
    # Therefore positions in this YAML are interpreted in that
    # composition-rotated sample coordinate frame. The measurement-axis
    # angle is an additional, independent rotation about the sample origin.
    axis_cfg = cfg["measurement_axis"]
    axis_angle_deg = float(axis_cfg["rotation_angle_deg"])
    print(
        "Measurement-axis rotation:",
        f"{axis_angle_deg:g} degrees anticlockwise"
    )

    # --------------------------------------------------------
    # Load composition fractions, preserving L01/L02 YAML order
    # --------------------------------------------------------
    composition_df = load_composition_table(cfg)
    composition_lookup = {}
    if composition_df is not None:
        composition_lookup = {
            row["position"]: row
            for _, row in composition_df.iterrows()
        }

    # --------------------------------------------------------
    # Extract spectra at the line positions
    # --------------------------------------------------------
    positions = cfg["line_positions"]
    roi_cfg = cfg["roi"]
    roi_x_mm = float(roi_cfg["size_x_mm"])
    roi_y_mm = float(roi_cfg["size_y_mm"])

    if roi_x_mm <= 0 or roi_y_mm <= 0:
        raise ValueError("ROI dimensions must be positive.")

    coordinate_cfg = cfg["coordinate_mapping"]
    x_sign = int(coordinate_cfg["x_direction"])
    y_sign = int(coordinate_cfg["y_direction"])
    if x_sign not in (-1, 1) or y_sign not in (-1, 1):
        raise ValueError("Coordinate direction values must be +1 or -1.")

    spectra = []
    derived_spectra = []
    records = []

    for index, point in enumerate(positions, start=1):
        label = position_label(index, point)
        phi = float(point.get("phi_deg", 0.0))
        x_original = float(point["x_mm"])
        y_original = float(point["y_mm"])

        # Rotate the nominal position about the sample origin.
        x_rotated, y_rotated = rotate_xy(
            x_original, y_original, axis_angle_deg
        )

        spectrum, n_pixels, pixel_bounds, pixel_center = (
            extract_rotated_rect_mean_spectrum(
                data=selected_data,
                film_mask=film,
                origin_xy=film_center,
                pixel_mm=pixel_mm,
                x_sign=x_sign,
                y_sign=y_sign,
                center_xy_mm=(x_rotated, y_rotated),
                axis_angle_deg=axis_angle_deg,
                roi_x_mm=roi_x_mm,
                roi_y_mm=roi_y_mm,
                min_valid_pixels=int(roi_cfg["minimum_valid_pixels"])
            )
        )

        spectra.append(spectrum)

        derived_spectrum, derived_n_pixels, _, _ = extract_rotated_rect_mean_spectrum(
            data=selected_derived_data,
            film_mask=film,
            origin_xy=film_center,
            pixel_mm=pixel_mm,
            x_sign=x_sign,
            y_sign=y_sign,
            center_xy_mm=(x_rotated, y_rotated),
            axis_angle_deg=axis_angle_deg,
            roi_x_mm=roi_x_mm,
            roi_y_mm=roi_y_mm,
            min_valid_pixels=int(roi_cfg["minimum_valid_pixels"])
        )
        if derived_n_pixels != n_pixels:
            raise RuntimeError(f"{label}: signal and derived ROI masks differ.")
        derived_spectra.append(derived_spectrum)

        comp_row = composition_lookup.get(label)
        cu_fraction = (
            float(comp_row["Cu_fraction"])
            if comp_row is not None and pd.notna(comp_row["Cu_fraction"])
            else np.nan
        )
        zn_fraction = (
            float(comp_row["Zn_fraction"])
            if comp_row is not None and pd.notna(comp_row["Zn_fraction"])
            else np.nan
        )

        records.append({
            "position": label,
            "phi_deg": phi,
            "x_input_mm": x_original,
            "y_input_mm": y_original,
            "axis_rotation_deg": axis_angle_deg,
            "x_rotated_mm": x_rotated,
            "y_rotated_mm": y_rotated,
            "roi_x_mm": roi_x_mm,
            "roi_y_mm": roi_y_mm,
            "valid_film_pixels": n_pixels,
            "center_column_px": pixel_center[0],
            "center_row_px": pixel_center[1],
            "Cu_fraction": cu_fraction,
            "Zn_fraction": zn_fraction,
        })

        print(
            f"{label}: input centre=({x_original:.3f}, {y_original:.3f}) mm; "
            f"rotated centre=({x_rotated:.3f}, {y_rotated:.3f}) mm; "
            f"ROI={roi_x_mm:g} x {roi_y_mm:g} mm; "
            f"{n_pixels} valid pixels; Cu={cu_fraction}; Zn={zn_fraction}"
        )

    spectra_matrix = np.asarray(spectra, dtype=float)
    derived_spectra_matrix = np.asarray(derived_spectra, dtype=float)
    records_df = pd.DataFrame(records)

    # --------------------------------------------------------
    # Save merged position/composition/spectrum table
    # --------------------------------------------------------
    combined_data = {"wavelength_nm": selected_wavelengths}
    for i, rec in records_df.iterrows():
        combined_data[f'{rec["position"]}_intensity'] = spectra_matrix[i, :]

    combined_spectra_df = pd.DataFrame(combined_data)
    combined_spectra_path = output_dir / cfg["spectra"]["combined_csv_filename"]
    combined_spectra_df.to_csv(combined_spectra_path, index=False)

    metadata_path = output_dir / cfg["spectra"]["position_metadata_filename"]
    records_df.to_csv(metadata_path, index=False)

    # A compact position-level CSV makes joining with composition easy.
    position_csv_path = output_dir / cfg["composition"]["matched_positions_filename"]
    records_df.to_csv(position_csv_path, index=False)

    # --------------------------------------------------------
    # Combined spectrum plot
    # --------------------------------------------------------
    spectra_cfg = cfg["spectra"]
    fig, ax = plt.subplots(figsize=tuple(spectra_cfg["figure_size"]))

    # Generate a distinct colour for every measurement position.
    # The number of colours adapts automatically to the number of spectra.
    n_spectra = len(records_df)
    spectrum_cmap = plt.get_cmap("turbo", max(n_spectra, 1))

    for i, rec in records_df.iterrows():
        label = rec["position"]
        cu = rec["Cu_fraction"]
        legend_label = label if not np.isfinite(cu) else f"{label} (Cu={cu:.3f})"
        ax.plot(
            selected_wavelengths,
            spectra_matrix[i],
            color=spectrum_cmap(i),
            linewidth=spectra_cfg["line_width"],
            label=legend_label
        )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(spectra_cfg["y_label"])
    ax.set_title("Mean spectra at line positions")
    ax.grid(spectra_cfg["grid"], alpha=spectra_cfg["grid_alpha"])
    ax.legend(
        fontsize=spectra_cfg["legend_fontsize"],
        ncol=spectra_cfg["legend_columns"]
    )
    fig.tight_layout()
    combined_plot_path = output_dir / spectra_cfg["combined_plot_filename"]
    fig.savefig(
        combined_plot_path,
        dpi=spectra_cfg["dpi"],
        bbox_inches="tight"
    )
    plt.close(fig)

    # Save derived spectra separately; keep the original signal spectra intact.
    derived_combined_data = {"wavelength_nm": selected_wavelengths}
    for i, rec in records_df.iterrows():
        derived_combined_data[f'{rec["position"]}_{derived_label.lower().replace("-", "_")}'] = derived_spectra_matrix[i, :]
    derived_spectra_df = pd.DataFrame(derived_combined_data)
    derived_csv_name = cfg["optical_analysis"]["derived_spectra"]["combined_csv_filename"]
    derived_spectra_df.to_csv(output_dir / derived_csv_name, index=False)

    derived_plot_cfg = cfg["optical_analysis"]["derived_spectra"]
    fig, ax = plt.subplots(figsize=tuple(spectra_cfg["figure_size"]))
    spectrum_cmap = plt.get_cmap("turbo", max(len(records_df), 1))
    for i, rec in records_df.iterrows():
        pos_label = rec["position"]
        cu = rec["Cu_fraction"]
        legend_label = pos_label if not np.isfinite(cu) else f"{pos_label} (Cu={cu:.3f})"
        ax.plot(
            selected_wavelengths,
            derived_spectra_matrix[i],
            color=spectrum_cmap(i),
            linewidth=spectra_cfg["line_width"],
            label=legend_label
        )
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(derived_label)
    ax.set_title(f"Mean {derived_label.lower()} spectra at line positions")
    ax.grid(spectra_cfg["grid"], alpha=spectra_cfg["grid_alpha"])
    ax.legend(fontsize=spectra_cfg["legend_fontsize"], ncol=spectra_cfg["legend_columns"])
    fig.tight_layout()
    derived_plot_path = output_dir / derived_plot_cfg["combined_plot_filename"]
    fig.savefig(derived_plot_path, dpi=spectra_cfg["dpi"], bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------
    # Individual spectrum plots and CSVs
    # --------------------------------------------------------
    for i, rec in records_df.iterrows():
        label = rec["position"]
        if spectra_cfg["save_individual_csv"]:
            np.savetxt(
                output_dir / f"{label}_spectrum.csv",
                np.column_stack((selected_wavelengths, spectra_matrix[i])),
                delimiter=",",
                header="wavelength_nm,mean_intensity",
                comments=""
            )

        if spectra_cfg["save_individual_plots"]:
            fig, ax = plt.subplots(figsize=tuple(spectra_cfg["figure_size"]))
            ax.plot(
                selected_wavelengths,
                spectra_matrix[i],
                color=spectra_cfg["individual_line_color"],
                linewidth=spectra_cfg["line_width"]
            )
            ax.set_xlabel("Wavelength (nm)")
            ax.set_ylabel(spectra_cfg["y_label"])
            ax.set_title(f'{label} mean spectrum')
            ax.grid(spectra_cfg["grid"], alpha=spectra_cfg["grid_alpha"])
            fig.tight_layout()
            fig.savefig(
                output_dir / f"{label}_spectrum.png",
                dpi=spectra_cfg["dpi"],
                bbox_inches="tight"
            )
            plt.close(fig)

    # Derived per-position spectra files.
    derived_individual_cfg = cfg["optical_analysis"]["derived_spectra"]
    if derived_individual_cfg.get("save_individual_csv", True):
        for i, rec in records_df.iterrows():
            np.savetxt(
                output_dir / f'{rec["position"]}_derived_spectrum.csv',
                np.column_stack((selected_wavelengths, derived_spectra_matrix[i])),
                delimiter=",",
                header=f"wavelength_nm,{derived_label.lower().replace('-', '_')}",
                comments=""
            )

    # --------------------------------------------------------
    # Exploratory pseudo-Tauc plots from reflection pseudo-absorbance
    # --------------------------------------------------------
    tauc_cfg = cfg.get("tauc_analysis", {"enabled": False})
    if tauc_cfg.get("enabled", False):
        if optical_mode != "reflection":
            raise ValueError(
                "tauc_analysis currently expects reflection pseudo-absorbance. "
                "Set optical_analysis.mode='reflection' or disable tauc_analysis."
            )
        save_pseudo_tauc_plots(
            output_dir=output_dir,
            wavelengths_nm=selected_wavelengths,
            spectra_matrix=derived_spectra_matrix,
            records_df=records_df,
            tauc_cfg=tauc_cfg,
            dpi=spectra_cfg["dpi"],
            figure_size=spectra_cfg["figure_size"],
        )

    # --------------------------------------------------------
    # ROI preview: show rotated rectangles on integrated map
    # --------------------------------------------------------
    preview_cfg = cfg["roi_preview"]
    if preview_cfg["save"]:
        fig, ax = plt.subplots(figsize=tuple(preview_cfg["figure_size"]))
        ax.imshow(
            integrated_map,
            cmap=map_cfg["colormap"],
            extent=extent,
            origin="upper",
            interpolation="nearest",
            aspect="equal",
            vmin=map_cfg.get("color_min"),
            vmax=map_cfg.get("color_max")
        )

        theta = np.deg2rad(axis_angle_deg)
        c, s = np.cos(theta), np.sin(theta)

        # Convert physical sample-coordinate corners to image display
        # coordinates exactly once. The plot uses image Y (downwards).
        origin_plot_x = film_center[0] * pixel_mm
        origin_plot_y = film_center[1] * pixel_mm

        for rec in records:
            local_corners = np.array([
                [-roi_x_mm / 2, -roi_y_mm / 2],
                [ roi_x_mm / 2, -roi_y_mm / 2],
                [ roi_x_mm / 2,  roi_y_mm / 2],
                [-roi_x_mm / 2,  roi_y_mm / 2],
            ])

            # Rotate ROI corners in the physical sample XY frame.
            rotation = np.array([[c, -s], [s, c]])
            rotated_offsets = local_corners @ rotation.T
            sample_x = rec["x_rotated_mm"] + rotated_offsets[:, 0]
            sample_y = rec["y_rotated_mm"] + rotated_offsets[:, 1]

            # Physical sample XY -> image display coordinates.
            corners_plot = np.column_stack((
                origin_plot_x + x_sign * sample_x,
                origin_plot_y - y_sign * sample_y
            ))

            cx = origin_plot_x + x_sign * rec["x_rotated_mm"]
            cy = origin_plot_y - y_sign * rec["y_rotated_mm"]

            patch = Polygon(
                corners_plot,
                closed=True,
                fill=False,
                edgecolor=preview_cfg["rectangle_color"],
                linewidth=preview_cfg["rectangle_linewidth"]
            )
            ax.add_patch(patch)
            ax.text(
                cx,
                cy,
                rec["position"],
                color=preview_cfg["label_color"],
                fontsize=preview_cfg["label_fontsize"],
                ha="center",
                va="center"
            )

        ax.set_title(
            f"Spectral ROIs (axis rotation {axis_angle_deg:g}°)"
        )
        ax.set_xlabel("Image X position (mm)")
        ax.set_ylabel("Image Y position (mm)")
        fig.tight_layout()
        preview_path = output_dir / preview_cfg["filename"]
        fig.savefig(preview_path, dpi=preview_cfg["dpi"], bbox_inches="tight")
        plt.close(fig)

    # --------------------------------------------------------
    # Composition versus spectral response
    # --------------------------------------------------------
    comp_cfg = cfg["composition"]
    if composition_df is not None:
        matched = records_df.dropna(
            subset=["Cu_fraction", "Zn_fraction"]
        ).copy()

        if len(matched) < 3:
            print(
                "WARNING: Fewer than three positions have matched Cu/Zn "
                "fractions. Correlation analysis will be skipped."
            )
        else:
            matched_indices = [
                records_df.index[records_df["position"] == label][0]
                for label in matched["position"]
            ]
            matched_spectra = spectra_matrix[matched_indices, :]
            matched_derived_spectra = derived_spectra_matrix[matched_indices, :]

            cu_corr = pearson_correlation_by_wavelength(
                matched_spectra, matched["Cu_fraction"].to_numpy()
            )
            zn_corr = pearson_correlation_by_wavelength(
                matched_spectra, matched["Zn_fraction"].to_numpy()
            )
            cu_derived_corr = pearson_correlation_by_wavelength(
                matched_derived_spectra, matched["Cu_fraction"].to_numpy()
            )
            zn_derived_corr = pearson_correlation_by_wavelength(
                matched_derived_spectra, matched["Zn_fraction"].to_numpy()
            )

            correlation_df = pd.DataFrame({
                "wavelength_nm": selected_wavelengths,
                "pearson_r_intensity_vs_Cu_fraction": cu_corr,
                "pearson_r_intensity_vs_Zn_fraction": zn_corr,
                f"pearson_r_{derived_label.lower().replace('-', '_')}_vs_Cu_fraction": cu_derived_corr,
                f"pearson_r_{derived_label.lower().replace('-', '_')}_vs_Zn_fraction": zn_derived_corr,
            })
            correlation_csv = output_dir / comp_cfg["correlation_csv_filename"]
            correlation_df.to_csv(correlation_csv, index=False)

            # Plot correlation coefficient as a function of wavelength.
            corr_plot_cfg = comp_cfg["correlation_plot"]
            if corr_plot_cfg["save"]:
                fig, ax = plt.subplots(
                    figsize=tuple(corr_plot_cfg["figure_size"])
                )
                ax.plot(
                    selected_wavelengths, cu_corr,
                    label="Cu fraction", linewidth=2
                )
                ax.plot(
                    selected_wavelengths, zn_corr,
                    label="Zn fraction (original signal)", linewidth=2
                )
                ax.plot(
                    selected_wavelengths, cu_derived_corr,
                    label=f"Cu vs {derived_label.lower()}",
                    linewidth=1.8, linestyle="--"
                )
                ax.plot(
                    selected_wavelengths, zn_derived_corr,
                    label=f"Zn vs {derived_label.lower()}",
                    linewidth=1.8, linestyle="--"
                )
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_ylim(-1.05, 1.05)
                ax.set_xlabel("Wavelength (nm)")
                ax.set_ylabel("Pearson correlation coefficient (r)")
                ax.set_title("Optical spectra–composition correlation")
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(
                    output_dir / corr_plot_cfg["filename"],
                    dpi=corr_plot_cfg["dpi"],
                    bbox_inches="tight"
                )
                plt.close(fig)

            # Also compare wavelength-integrated intensity with Cu/Zn.
            # Integration is performed on the extracted mean spectra.
            position_integrals = np.trapezoid(
                matched_spectra,
                x=selected_wavelengths,
                axis=1
            )
            matched["integrated_spectral_intensity"] = position_integrals
            matched["integrated_derived_quantity"] = np.trapezoid(
                matched_derived_spectra,
                x=selected_wavelengths,
                axis=1
            )
            scatter_cfg = comp_cfg["fraction_scatter"]
            if scatter_cfg["save"]:
                fig, axes = plt.subplots(
                    1, 2, figsize=tuple(scatter_cfg["figure_size"])
                )
                axes[0].scatter(
                    matched["Cu_fraction"],
                    matched["integrated_spectral_intensity"]
                )
                axes[0].set_xlabel("Cu fraction")
                axes[0].set_ylabel("Integrated spectral intensity")
                axes[0].set_title("Integrated intensity vs Cu fraction")
                axes[0].grid(True, alpha=0.3)

                axes[1].scatter(
                    matched["Zn_fraction"],
                    matched["integrated_spectral_intensity"]
                )
                axes[1].set_xlabel("Zn fraction")
                axes[1].set_ylabel("Integrated spectral intensity")
                axes[1].set_title("Integrated intensity vs Zn fraction")
                axes[1].grid(True, alpha=0.3)

                fig.tight_layout()
                fig.savefig(
                    output_dir / scatter_cfg["filename"],
                    dpi=scatter_cfg["dpi"],
                    bbox_inches="tight"
                )
                plt.close(fig)

            matched.to_csv(
                output_dir / comp_cfg["matched_positions_filename"],
                index=False
            )

            print(
                f"Composition correlation calculated using "
                f"{len(matched)} matched positions."
            )
    else:
        print(
            "Composition CSV disabled: spectra were extracted, "
            "but composition correlation was not calculated."
        )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------
    print("\nAnalysis completed.")
    print("------------------------------")
    print("Input HDR:", hdr_path)
    print("Output folder:", output_dir.resolve())
    print("Integrated original-signal map:", map_path.name)
    print("Integrated derived map:", derived_map_path.name)
    if rgb_path is not None:
        print("RGB sample image:", rgb_path.name)
    print("Derived spectra:", derived_plot_path.name)
    print("ROI preview:", preview_cfg["filename"])
    print("Combined spectra:", combined_plot_path.name)
    print("Position metadata:", metadata_path.name)
    print("Measurement-axis rotation:", f"{axis_angle_deg:g}°")
    print("ROI size:", f"{roi_x_mm:g} × {roi_y_mm:g} mm")
    print("Optical mode:", optical_mode)
    print("Applied scale factor:", scale_factor)
    print("Derived quantity:", derived_label)
    print("Smoothing/filtering: none")


if __name__ == "__main__":
    main()
