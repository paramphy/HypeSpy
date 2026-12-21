
"""
CuS-ZnS hyperspectral derivative analysis
==========================================

Tests HyperspectralSpy spectral derivative functionality using the
same sample geometry and ROI extraction workflow as the existing
hyperspectral-line-analysis.py.

Outputs:
    1. Original reflectance spectra
    2. First derivative spectra
    3. Second derivative spectra
    4. Individual ROI derivative plots
    5. First derivative spatial maps
    6. Second derivative spatial maps
    7. CSV files containing extracted spectra and derivatives

No smoothing or interpolation is applied.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

from hyperspectralspy.io import ENVIReader
from hyperspectralspy import HyperspectralCube


# ============================================================
# CONFIGURATION
# ============================================================

CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.yaml"


# ============================================================
# GENERAL FUNCTIONS
# ============================================================

def load_config(path):
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_reflectance_scale_factor(hdr_path):

    text = hdr_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    patterns = [
        r"^\s*reflectance\s+scale\s+factor\s*=\s*([0-9.eE+-]+)",
        r"^\s*reflectance_scale_factor\s*=\s*([0-9.eE+-]+)",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE | re.MULTILINE
        )

        if match:

            factor = float(match.group(1))

            if factor <= 0:
                raise ValueError("Invalid reflectance scale factor.")

            return factor

    raise ValueError(
        "Reflectance scale factor not found in HDR."
    )


def read_pixel_size_mm(hdr_path, unit="m"):

    text = hdr_path.read_text(encoding="utf-8")

    match = re.search(
        r"^\s*pixel size\s*=\s*([0-9.eE+-]+)",
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if not match:
        raise ValueError("Pixel size not found in HDR.")

    value = float(match.group(1))

    factors = {
        "m": 1000.0,
        "mm": 1.0,
        "um": 0.001,
        "µm": 0.001,
    }

    return value * factors[unit.lower()]


def circular_mask(shape, center_xy, radius_px):

    height, width = shape

    cx, cy = center_xy

    y, x = np.ogrid[:height, :width]

    return (
        (x - cx) ** 2 + (y - cy) ** 2
        <= radius_px ** 2
    )


def rotate_xy(x, y, angle_deg):

    angle = np.deg2rad(angle_deg)

    c = np.cos(angle)
    s = np.sin(angle)

    return (
        x * c - y * s,
        x * s + y * c
    )


def position_label(index, point):

    return str(point.get("label", f"L{index:02d}"))


# ============================================================
# ROI EXTRACTION
# ============================================================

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
    min_valid_pixels=1,
):

    height, width, _ = data.shape

    cx_mm, cy_mm = center_xy_mm

    center_col = (
        origin_xy[0]
        + x_sign * cx_mm / pixel_mm
    )

    center_row = (
        origin_xy[1]
        - y_sign * cy_mm / pixel_mm
    )

    half_x_px = roi_x_mm / (2 * pixel_mm)
    half_y_px = roi_y_mm / (2 * pixel_mm)

    pad = int(
        np.ceil(max(half_x_px, half_y_px))
    ) + 2

    c0 = max(0, int(np.floor(center_col)) - pad)
    c1 = min(width, int(np.ceil(center_col)) + pad + 1)

    r0 = max(0, int(np.floor(center_row)) - pad)
    r1 = min(height, int(np.ceil(center_row)) + pad + 1)

    if c0 >= c1 or r0 >= r1:
        raise ValueError("ROI lies outside the image.")

    rows = np.arange(r0, r1)[:, None]
    cols = np.arange(c0, c1)[None, :]

    pixel_x = (
        (cols - origin_xy[0])
        * pixel_mm
        * x_sign
    )

    pixel_y = (
        -(rows - origin_xy[1])
        * pixel_mm
        * y_sign
    )

    dx = pixel_x - cx_mm
    dy = pixel_y - cy_mm

    angle = np.deg2rad(axis_angle_deg)

    c = np.cos(angle)
    s = np.sin(angle)

    local_x = dx * c + dy * s
    local_y = -dx * s + dy * c

    inside_rectangle = (
        (np.abs(local_x) <= roi_x_mm / 2)
        & (np.abs(local_y) <= roi_y_mm / 2)
    )

    inside_film = film_mask[r0:r1, c0:c1]

    valid = (
        inside_rectangle
        & inside_film
    )

    n_valid = int(valid.sum())

    if n_valid < min_valid_pixels:

        raise ValueError(
            f"ROI contains only {n_valid} valid pixels."
        )

    roi_block = data[r0:r1, c0:c1, :]

    mean_spectrum = np.nanmean(
        np.where(
            valid[:, :, None],
            roi_block,
            np.nan
        ),
        axis=(0, 1)
    )

    return mean_spectrum, n_valid


# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_combined_spectra(
    wavelengths,
    spectra,
    labels,
    output_dir,
    filename,
    title,
    ylabel,
):

    fig, ax = plt.subplots(figsize=(11, 6))

    cmap = plt.get_cmap(
        "turbo",
        max(len(labels), 1)
    )

    for i, label in enumerate(labels):

        ax.plot(
            wavelengths,
            spectra[i],
            color=cmap(i),
            linewidth=1.5,
            label=label
        )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(alpha=0.3)
    ax.legend(ncol=2)

    fig.tight_layout()

    fig.savefig(
        output_dir / filename,
        dpi=300
    )

    plt.close(fig)


def plot_individual_spectra(
    wavelengths,
    spectra,
    labels,
    output_dir,
    prefix,
    ylabel,
):

    for i, label in enumerate(labels):

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            wavelengths,
            spectra[i],
            color="black",
            linewidth=1.5
        )

        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(ylabel)

        ax.set_title(label)

        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{label}_{prefix}.png",
            dpi=300
        )

        plt.close(fig)


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    cfg = load_config(CONFIG_FILE)

    # --------------------------------------------------------
    # Load experimental data
    # --------------------------------------------------------

    hdr_path = Path(cfg["input"]["hdr_file"])

    output_dir = (
        Path(cfg["output"]["root_folder"])
        / f"{hdr_path.stem}_derivatives"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading:", hdr_path)

    raw_cube = ENVIReader(str(hdr_path)).read()

    print("Original cube shape:", raw_cube.data.shape)

    wavelengths = np.asarray(
        raw_cube.wavelengths,
        dtype=float
    )

    # --------------------------------------------------------
    # Reflectance scaling
    # --------------------------------------------------------

    scale_factor = read_reflectance_scale_factor(
        hdr_path
    )

    reflectance = (
        raw_cube.data.astype(np.float32)
        / scale_factor
    )

    print("Reflectance scale factor:", scale_factor)

    # --------------------------------------------------------
    # Rotate cube by 180 degrees
    # --------------------------------------------------------

    if cfg["rotation"]["rotate_cube_180"]:

        reflectance = np.rot90(
            reflectance,
            k=2,
            axes=(0, 1)
        )

    # --------------------------------------------------------
    # Construct HyperspectralCube
    # --------------------------------------------------------

    cube = HyperspectralCube(
        data=reflectance,
        wavelengths=wavelengths,
        metadata=raw_cube.metadata.copy(),
        name="CuS-ZnS Reflectance"
    )

    print("Processed cube:", cube.shape)

    # --------------------------------------------------------
    # Spatial calibration
    # --------------------------------------------------------

    cal_cfg = cfg["spatial_calibration"]

    if cal_cfg.get("pixel_size_mm") is not None:

        pixel_mm = float(
            cal_cfg["pixel_size_mm"]
        )

    else:

        pixel_mm = read_pixel_size_mm(
            hdr_path,
            cal_cfg["pixel_size_unit"]
        )

    print("Pixel size:", pixel_mm, "mm")

    # --------------------------------------------------------
    # Circular sample mask
    # --------------------------------------------------------

    film_cfg = cfg["film_mask"]

    film_center = tuple(
        film_cfg["center_pixel_xy"]
    )

    film = circular_mask(
        cube.shape[:2],
        film_center,
        float(film_cfg["radius_pixels"])
    )

    # --------------------------------------------------------
    # Spectral range
    # --------------------------------------------------------

    spectral_cfg = cfg["spectral"]

    wl_min = float(
        spectral_cfg["wavelength_min_nm"]
    )

    wl_max = float(
        spectral_cfg["wavelength_max_nm"]
    )

    band_mask = (
        (wavelengths >= wl_min)
        & (wavelengths <= wl_max)
    )

    selected_wavelengths = wavelengths[band_mask]

    if selected_wavelengths.size < 3:
        raise ValueError(
            "At least three spectral bands are required."
        )

    selected_data = cube.data[:, :, band_mask]

    # Construct a cube with the selected spectral interval.
    selected_cube = HyperspectralCube(
        data=selected_data.copy(),
        wavelengths=selected_wavelengths.copy(),
        metadata=cube.metadata.copy(),
        name="CuS-ZnS Selected Reflectance"
    )

    # --------------------------------------------------------
    # Calculate derivatives using HyperspectralSpy
    # --------------------------------------------------------

    print("Calculating first derivative...")

    first_cube = selected_cube.analysis.first_derivative()

    print("Calculating second derivative...")

    second_cube = selected_cube.analysis.second_derivative()

    first_data = first_cube.data
    second_data = second_cube.data

    # --------------------------------------------------------
    # Apply film mask to derivative maps
    # --------------------------------------------------------

    first_data = np.where(
        film[:, :, None],
        first_data,
        np.nan
    )

    second_data = np.where(
        film[:, :, None],
        second_data,
        np.nan
    )

    # --------------------------------------------------------
    # Measurement-axis rotation
    # --------------------------------------------------------

    axis_angle = float(
        cfg["measurement_axis"]["rotation_angle_deg"]
    )

    coordinate_cfg = cfg["coordinate_mapping"]

    x_sign = int(coordinate_cfg["x_direction"])
    y_sign = int(coordinate_cfg["y_direction"])

    # --------------------------------------------------------
    # ROI configuration
    # --------------------------------------------------------

    roi_cfg = cfg["roi"]

    roi_x_mm = float(roi_cfg["size_x_mm"])
    roi_y_mm = float(roi_cfg["size_y_mm"])

    positions = cfg["line_positions"]

    spectra = []
    first_spectra = []
    second_spectra = []

    labels = []
    valid_pixel_counts = []

    # --------------------------------------------------------
    # Extract spectra from the CuS-ZnS measurement positions
    # --------------------------------------------------------

    for index, point in enumerate(positions, start=1):

        label = position_label(index, point)

        x_original = float(point["x_mm"])
        y_original = float(point["y_mm"])

        x_rotated, y_rotated = rotate_xy(
            x_original,
            y_original,
            axis_angle
        )

        center = (
            x_rotated,
            y_rotated
        )

        original_spectrum, n_pixels = (
            extract_rotated_rect_mean_spectrum(
                data=selected_data,
                film_mask=film,
                origin_xy=film_center,
                pixel_mm=pixel_mm,
                x_sign=x_sign,
                y_sign=y_sign,
                center_xy_mm=center,
                axis_angle_deg=axis_angle,
                roi_x_mm=roi_x_mm,
                roi_y_mm=roi_y_mm,
                min_valid_pixels=int(
                    roi_cfg["minimum_valid_pixels"]
                )
            )
        )

        first_spectrum, _ = (
            extract_rotated_rect_mean_spectrum(
                data=first_data,
                film_mask=film,
                origin_xy=film_center,
                pixel_mm=pixel_mm,
                x_sign=x_sign,
                y_sign=y_sign,
                center_xy_mm=center,
                axis_angle_deg=axis_angle,
                roi_x_mm=roi_x_mm,
                roi_y_mm=roi_y_mm,
                min_valid_pixels=int(
                    roi_cfg["minimum_valid_pixels"]
                )
            )
        )

        second_spectrum, _ = (
            extract_rotated_rect_mean_spectrum(
                data=second_data,
                film_mask=film,
                origin_xy=film_center,
                pixel_mm=pixel_mm,
                x_sign=x_sign,
                y_sign=y_sign,
                center_xy_mm=center,
                axis_angle_deg=axis_angle,
                roi_x_mm=roi_x_mm,
                roi_y_mm=roi_y_mm,
                min_valid_pixels=int(
                    roi_cfg["minimum_valid_pixels"]
                )
            )
        )

        labels.append(label)

        spectra.append(original_spectrum)
        first_spectra.append(first_spectrum)
        second_spectra.append(second_spectrum)

        valid_pixel_counts.append(n_pixels)

        print(
            f"{label}: "
            f"centre=({x_rotated:.3f}, {y_rotated:.3f}) mm, "
            f"valid pixels={n_pixels}"
        )

    spectra = np.asarray(spectra)
    first_spectra = np.asarray(first_spectra)
    second_spectra = np.asarray(second_spectra)

    # --------------------------------------------------------
    # Save CSV data
    # --------------------------------------------------------

    output_table = {
        "wavelength_nm": selected_wavelengths
    }

    for i, label in enumerate(labels):

        output_table[f"{label}_reflectance"] = spectra[i]

        output_table[f"{label}_first_derivative"] = (
            first_spectra[i]
        )

        output_table[f"{label}_second_derivative"] = (
            second_spectra[i]
        )

    df = pd.DataFrame(output_table)

    df.to_csv(
        output_dir / "CuS_ZnS_derivative_spectra.csv",
        index=False
    )

    pd.DataFrame({
        "position": labels,
        "valid_pixels": valid_pixel_counts
    }).to_csv(
        output_dir / "ROI_metadata.csv",
        index=False
    )

    # --------------------------------------------------------
    # Combined plots
    # --------------------------------------------------------

    plot_combined_spectra(
        selected_wavelengths,
        spectra,
        labels,
        output_dir,
        "01_original_reflectance.png",
        "CuS-ZnS Reflectance Spectra",
        "Reflectance"
    )

    plot_combined_spectra(
        selected_wavelengths,
        first_spectra,
        labels,
        output_dir,
        "02_first_derivative.png",
        "First Spectral Derivative",
        "dR/dλ (nm⁻¹)"
    )

    plot_combined_spectra(
        selected_wavelengths,
        second_spectra,
        labels,
        output_dir,
        "03_second_derivative.png",
        "Second Spectral Derivative",
        "d²R/dλ² (nm⁻²)"
    )

    # --------------------------------------------------------
    # Individual plots
    # --------------------------------------------------------

    plot_individual_spectra(
        selected_wavelengths,
        first_spectra,
        labels,
        output_dir,
        "first_derivative",
        "dR/dλ (nm⁻¹)"
    )

    plot_individual_spectra(
        selected_wavelengths,
        second_spectra,
        labels,
        output_dir,
        "second_derivative",
        "d²R/dλ² (nm⁻²)"
    )

    # --------------------------------------------------------
    # Spatial derivative maps
    # --------------------------------------------------------

    selected_bands = [
        50,
        100,
        150,
        200,
    ]

    for band in selected_bands:

        if band >= len(selected_wavelengths):
            continue

        wavelength = selected_wavelengths[band]

        for data, name, cmap in [
            (first_data, "first", "RdBu_r"),
            (second_data, "second", "RdBu_r"),
        ]:

            fig, ax = plt.subplots(figsize=(8, 7))

            image = ax.imshow(
                data[:, :, band],
                cmap=cmap,
                origin="upper"
            )

            fig.colorbar(
                image,
                ax=ax,
                label=name + " derivative"
            )

            ax.set_title(
                f"{name.title()} derivative at "
                f"{wavelength:.2f} nm"
            )

            ax.set_xlabel("Sample")
            ax.set_ylabel("Line")

            fig.tight_layout()

            fig.savefig(
                output_dir
                / f"{name}_derivative_band_{band:03d}.png",
                dpi=300
            )

            plt.close(fig)

    # --------------------------------------------------------
    # Save derivative cubes
    # --------------------------------------------------------

    np.save(
        output_dir / "first_derivative_cube.npy",
        first_data
    )

    np.save(
        output_dir / "second_derivative_cube.npy",
        second_data
    )

    print("\nDerivative analysis completed.")
    print("Output folder:", output_dir.resolve())


if __name__ == "__main__":
    main()
