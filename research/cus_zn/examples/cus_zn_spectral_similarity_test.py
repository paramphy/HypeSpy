
"""Neighbour spectral similarity test for the CuS-ZnS sample.

Run from the repository root:

python examples/cus_zn_spectral_similarity_test.py \
    --config config_hyperspectral_pseudo_tauc_fitting.yaml

Use --connectivity 4 for edge-sharing neighbours.
Use --connectivity 8 for edge-sharing and diagonal neighbours.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from hyperspectralspy import HyperspectralCube
from hyperspectralspy.io import ENVIReader


def read_reflectance_scale_factor(hdr_path):
    text = hdr_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    patterns = [
        r"^\s*reflectance\s+scale\s+factor\s*=\s*([0-9.eE+-]+)",
        r"^\s*reflectance_scale_factor\s*=\s*([0-9.eE+-]+)",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )

        if match:
            factor = float(match.group(1))

            if not np.isfinite(factor) or factor <= 0:
                raise ValueError(
                    f"Invalid reflectance scale factor: {factor}"
                )

            return factor

    raise ValueError(
        "Reflectance scale factor not found in ENVI HDR."
    )


def make_circular_mask(shape, center_xy, radius_px):
    height, width = shape
    cx, cy = map(float, center_xy)

    y, x = np.ogrid[:height, :width]

    return (
        (x - cx) ** 2 + (y - cy) ** 2
    ) <= float(radius_px) ** 2


def save_metric_map(
    array,
    title,
    colorbar_label,
    path,
    cmap,
    vmin=None,
    vmax=None,
):
    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(
        array,
        origin="upper",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(title)
    ax.set_xlabel("Sample (pixel)")
    ax.set_ylabel("Line (pixel)")

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )
    colorbar.set_label(colorbar_label)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(config_path, connectivity):

    with config_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    # --------------------------------------------------------
    # Input and output
    # --------------------------------------------------------

    hdr_path = Path(cfg["input"]["hdr_file"])

    if not hdr_path.exists():
        raise FileNotFoundError(
            f"HDR file not found: {hdr_path}"
        )

    output_dir = (
        Path(cfg["output"]["root_folder"])
        / f"{hdr_path.stem}_similarity"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load ENVI cube
    # --------------------------------------------------------

    print("Loading ENVI cube...")

    envi_cube = ENVIReader(str(hdr_path)).read()

    raw = np.asarray(
        envi_cube.data,
        dtype=np.float32,
    )

    wavelengths = np.asarray(
        envi_cube.wavelengths,
        dtype=np.float64,
    )

    print("Loaded cube:", raw.shape)

    # --------------------------------------------------------
    # Reflectance scaling
    # --------------------------------------------------------

    optical_cfg = cfg.get("optical_analysis", {})

    mode = str(
        optical_cfg.get("mode", "reflection")
    ).strip().lower()

    if mode != "reflection":
        raise ValueError(
            "This test currently expects reflection data."
        )

    scale_cfg = optical_cfg["reflection"]["scale_factor"]

    if scale_cfg.get("read_from_hdr", True):
        scale_factor = read_reflectance_scale_factor(hdr_path)
    else:
        scale_factor = float(scale_cfg["manual_factor"])

    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError(
            "Reflectance scale factor must be positive."
        )

    reflectance = raw / scale_factor

    print(
        f"Reflectance scale factor: {scale_factor:g}"
    )

    # --------------------------------------------------------
    # Spatial rotation
    # --------------------------------------------------------

    if cfg.get("rotation", {}).get("rotate_cube_180", False):

        reflectance = np.rot90(
            reflectance,
            k=2,
            axes=(0, 1),
        )

        print("Applied 180-degree spatial rotation.")

    # --------------------------------------------------------
    # Circular film mask
    # --------------------------------------------------------

    film_cfg = cfg["film_mask"]

    film_mask = make_circular_mask(
        reflectance.shape[:2],
        film_cfg["center_pixel_xy"],
        film_cfg["radius_pixels"],
    )

    print(
        f"Film mask pixels: {film_mask.sum():,}"
    )

    # --------------------------------------------------------
    # Wavelength selection
    # --------------------------------------------------------

    spectral_cfg = cfg["spectral"]

    wl_min = float(spectral_cfg["wavelength_min_nm"])
    wl_max = float(spectral_cfg["wavelength_max_nm"])

    band_mask = (
        (wavelengths >= wl_min)
        & (wavelengths <= wl_max)
    )

    selected_wavelengths = wavelengths[band_mask]

    if selected_wavelengths.size < 2:
        raise ValueError(
            "Configured wavelength range contains fewer than "
            "two spectral bands."
        )

    selected_data = reflectance[:, :, band_mask]

    # --------------------------------------------------------
    # Create analysis cube
    # --------------------------------------------------------

    analysis_cube = HyperspectralCube(
        data=selected_data,
        wavelengths=selected_wavelengths,
        metadata=envi_cube.metadata,
        name=f"{hdr_path.stem}_reflectance",
    )

    # --------------------------------------------------------
    # Neighbour similarity analysis
    # --------------------------------------------------------

    print(
        f"Running {connectivity}-neighbour similarity analysis..."
    )

    result = analysis_cube.analysis.neighbour_similarity(
        mask=film_mask,
        connectivity=connectivity,
    )

    maps = {
        "correlation": result.correlation,
        "spectral_angle_deg": result.spectral_angle,
        "euclidean_distance": result.euclidean_distance,
        "valid_neighbour_count": result.valid_neighbour_count,
        "correlation_count": result.correlation_count,
        "spectral_angle_count": result.spectral_angle_count,
        "euclidean_distance_count": result.euclidean_distance_count,
    }

    # Save the numerical maps without display scaling.
    for name, array in maps.items():
        np.save(
            output_dir / f"{name}.npy",
            array,
        )

    # --------------------------------------------------------
    # Pearson correlation map
    # --------------------------------------------------------

    save_metric_map(
        result.correlation,
        f"Neighbour spectral correlation ({connectivity}-connectivity)",
        "Mean Pearson correlation",
        output_dir / "neighbour_correlation_map.png",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    # --------------------------------------------------------
    # Spectral angle map
    # --------------------------------------------------------

    valid_angles = result.spectral_angle[
        np.isfinite(result.spectral_angle)
    ]

    angle_max = (
        float(np.percentile(valid_angles, 98))
        if valid_angles.size else 1.0
    )

    if angle_max <= 0:
        angle_max = 1.0

    save_metric_map(
        result.spectral_angle,
        f"Neighbour spectral angle ({connectivity}-connectivity)",
        "Mean SAM angle (degrees)",
        output_dir / "neighbour_spectral_angle_map.png",
        cmap="viridis",
        vmin=0,
        vmax=angle_max,
    )

    # --------------------------------------------------------
    # Euclidean distance map
    # --------------------------------------------------------

    valid_distances = result.euclidean_distance[
        np.isfinite(result.euclidean_distance)
    ]

    distance_max = (
        float(np.percentile(valid_distances, 98))
        if valid_distances.size else 1.0
    )

    if distance_max <= 0:
        distance_max = 1.0

    save_metric_map(
        result.euclidean_distance,
        f"Neighbour Euclidean distance ({connectivity}-connectivity)",
        "Mean Euclidean distance (reflectance units)",
        output_dir / "neighbour_euclidean_distance_map.png",
        cmap="magma",
        vmin=0,
        vmax=distance_max,
    )

    # --------------------------------------------------------
    # Valid comparison count map
    # --------------------------------------------------------

    save_metric_map(
        result.valid_neighbour_count.astype(float),
        "Valid neighbouring pixel comparisons",
        "Number of valid neighbours",
        output_dir / "valid_neighbour_count_map.png",
        cmap="viridis",
        vmin=0,
        vmax=connectivity,
    )

    # --------------------------------------------------------
    # Numerical summary
    # --------------------------------------------------------

    summary_rows = []

    for name, array in maps.items():

        values = np.asarray(array)[
            film_mask & np.isfinite(array)
        ]

        if values.size == 0:
            summary_rows.append({
                "metric": name,
                "n_pixels": 0,
            })
            continue

        summary_rows.append({
            "metric": name,
            "n_pixels": int(values.size),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "p05": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95)),
        })

    pd.DataFrame(summary_rows).to_csv(
        output_dir / "spectral_similarity_summary.csv",
        index=False,
    )

    print("\nSpectral similarity analysis completed.")
    print("Connectivity:", connectivity)
    print(
        "Wavelength range:",
        f"{selected_wavelengths[0]:.2f}–"
        f"{selected_wavelengths[-1]:.2f} nm",
    )
    print("Output directory:", output_dir.resolve())


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="CuS-ZnS neighbour spectral similarity analysis."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config.yaml",
    )

    parser.add_argument(
        "--connectivity",
        type=int,
        choices=(4, 8),
        default=8,
    )

    args = parser.parse_args()

    main(
        args.config,
        args.connectivity,
    )
