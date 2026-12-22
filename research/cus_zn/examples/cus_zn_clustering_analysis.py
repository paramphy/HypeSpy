
"""
CuS-ZnS combinatorial thin-film clustering analysis.

Pixel-wise spectral clustering of a hyperspectral reflectance cube.

Normalisation methods:
    - raw: Original reflectance spectra
    - l2: L2-normalised spectra
    - snv: Standard Normal Variate normalisation

The clustering is performed independently for each normalisation
method. Cluster mean spectra are always calculated from the original
reflectance data to preserve their physical reflectance values.

Outputs:
    - Cluster label maps
    - Cluster mean reflectance spectra
    - Cluster population CSV files
    - Clustering evaluation metrics
    - Cluster label arrays
    - Normalised spectral cubes
    - GMM probability maps (optional)

Run:
    python examples/cus_zn_clustering_analysis.py
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

from hyperspectralspy.io import ENVIReader
from hyperspectralspy import HyperspectralCube

from hyperspectralspy.analysis.clustering import (
    _prepare_spectra,
    minibatch_kmeans,
    kmeans,
    gaussian_mixture,
    dbscan,
    cluster_statistics,
    evaluate_clustering,
)


# ============================================================
# CONFIGURATION
# ============================================================

CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.yaml"

RANDOM_STATE = 42

# Algorithms to run:
# "minibatch_kmeans"
# "kmeans"
# "gaussian_mixture"
# "dbscan"

ALGORITHMS = [
    "minibatch_kmeans",
]

# Number of clusters to investigate.
K_VALUES = [2, 3, 4, 5]

# Spectral normalisation methods.
NORMALIZATION_METHODS = [
    "raw",
    "l2",
    "snv",
]

# MiniBatch K-Means configuration.
BATCH_SIZE = 4096

# K-Means fitting subset.
MAX_FIT_PIXELS = 50000

# GMM fitting subset.
MAX_GMM_FIT_PIXELS = 20000

# Evaluation subset.
MAX_EVALUATION_PIXELS = 10000

# DBSCAN safety limit.
MAX_DBSCAN_PIXELS = 20000

# Save probability maps for GMM.
SAVE_GMM_PROBABILITIES = True

# Display figures after saving.
SHOW_FIGURES = False

# Numerical tolerance for normalisation.
NORMALIZATION_EPS = 1e-12


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_config(path: Path):
    """Load YAML configuration."""

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_reflectance_scale_factor(hdr_path: Path):
    """Read reflectance scale factor from ENVI HDR."""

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
                    "Invalid reflectance scale factor."
                )

            return factor

    raise ValueError(
        "Reflectance scale factor was not found in HDR."
    )


def circular_mask(shape, center_xy, radius_px):
    """Create circular mask using image coordinates."""

    height, width = shape
    cx, cy = center_xy

    y, x = np.ogrid[:height, :width]

    return (
        (x - cx) ** 2
        + (y - cy) ** 2
        <= radius_px ** 2
    )


# ============================================================
# SPECTRAL NORMALISATION
# ============================================================

def normalize_spectra(data, method):
    """
    Normalise each pixel spectrum independently.

    Parameters
    ----------
    data : ndarray
        Hyperspectral cube with shape:
        (lines, samples, bands).

        Pixels outside the film may contain NaN.

    method : str
        Normalisation method:
            "raw"
            "l2"
            "snv"

    Returns
    -------
    ndarray
        Normalised hyperspectral cube.

    Notes
    -----
    Raw:
        Original reflectance spectra.

    L2:
        Each spectrum is divided by its Euclidean norm.

    SNV:
        Each spectrum is centred by its own mean and divided
        by its own standard deviation.

    No smoothing, filtering or interpolation is performed.
    """

    data = np.asarray(
        data,
        dtype=np.float32,
    )

    if data.ndim != 3:
        raise ValueError(
            "Input data must have shape "
            "(lines, samples, bands)."
        )

    method = method.lower()

    if method == "raw":
        return data.copy()

    if method not in ("l2", "snv"):
        raise ValueError(
            f"Unknown normalisation method: {method}"
        )

    lines, samples, bands = data.shape

    spectra = data.reshape(
        -1,
        bands,
    )

    output = np.full_like(
        spectra,
        np.nan,
    )

    # Only process complete, finite spectra.
    finite_rows = np.all(
        np.isfinite(spectra),
        axis=1,
    )

    valid_spectra = spectra[finite_rows]

    if valid_spectra.size == 0:
        raise ValueError(
            "No valid spectra available for normalisation."
        )

    if method == "l2":

        norms = np.linalg.norm(
            valid_spectra,
            axis=1,
            keepdims=True,
        )

        valid_norms = (
            norms[:, 0] > NORMALIZATION_EPS
        )

        normalised = np.full_like(
            valid_spectra,
            np.nan,
        )

        normalised[valid_norms] = (
            valid_spectra[valid_norms]
            / norms[valid_norms]
        )

    elif method == "snv":

        means = np.mean(
            valid_spectra,
            axis=1,
            keepdims=True,
        )

        stds = np.std(
            valid_spectra,
            axis=1,
            keepdims=True,
        )

        valid_stds = (
            stds[:, 0] > NORMALIZATION_EPS
        )

        normalised = np.full_like(
            valid_spectra,
            np.nan,
        )

        normalised[valid_stds] = (
            valid_spectra[valid_stds]
            - means[valid_stds]
        ) / stds[valid_stds]

    output[finite_rows] = normalised

    return output.reshape(
        lines,
        samples,
        bands,
    )


# ============================================================
# VISUALISATION AND OUTPUT HELPERS
# ============================================================

def save_cluster_map(
    labels,
    output_path,
    title,
    cmap="tab20",
):
    """Save spatial cluster-label map."""

    labels = np.asarray(labels)

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    masked = np.ma.masked_where(
        labels < 0,
        labels,
    )

    image = ax.imshow(
        masked,
        origin="upper",
        interpolation="nearest",
        cmap=cmap,
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    colorbar.set_label(
        "Cluster label"
    )

    ax.set_title(title)
    ax.set_xlabel("Sample (pixel)")
    ax.set_ylabel("Line (pixel)")
    ax.set_aspect("equal")

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


def save_mean_spectra(
    wavelengths,
    statistics,
    output_path,
    title,
):
    """
    Save and plot mean spectra of each cluster.

    These spectra are calculated from the original
    reflectance cube, not the normalised cube.
    """

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    csv_data = {
        "wavelength_nm": wavelengths,
    }

    for item in statistics["clusters"]:

        cluster_id = item["cluster"]
        spectrum = item["mean_spectrum"]

        ax.plot(
            wavelengths,
            spectrum,
            linewidth=1.6,
            label=f"Cluster {cluster_id}",
        )

        csv_data[
            f"cluster_{cluster_id}"
        ] = spectrum

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title(title)

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)

    pd.DataFrame(csv_data).to_csv(
        output_path.with_suffix(".csv"),
        index=False,
    )


def save_cluster_statistics(
    statistics,
    output_path,
):
    """Save cluster population information."""

    rows = []

    for item in statistics["clusters"]:

        rows.append({
            "cluster": item["cluster"],
            "pixel_count": item["pixel_count"],
            "percentage": item["percentage"],
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        output_path,
        index=False,
    )

    return df


def save_probability_maps(
    probability_cube,
    output_dir,
):
    """Save GMM component probability maps."""

    probabilities = probability_cube.data

    for component in range(
        probabilities.shape[2]
    ):

        output_path = (
            output_dir
            / f"gmm_probability_component_{component}.png"
        )

        fig, ax = plt.subplots(
            figsize=(8, 8)
        )

        image = ax.imshow(
            probabilities[:, :, component],
            origin="upper",
            cmap="viridis",
            vmin=0,
            vmax=1,
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Membership probability",
        )

        ax.set_title(
            f"GMM component {component} probability"
        )

        ax.set_xlabel("Sample (pixel)")
        ax.set_ylabel("Line (pixel)")
        ax.set_aspect("equal")

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        if SHOW_FIGURES:
            plt.show()

        plt.close(fig)


# ============================================================
# CLUSTERING HELPER
# ============================================================

def run_clustering(
    algorithm,
    analysis_cube,
    film_mask,
    n_clusters,
):
    """
    Run the selected clustering algorithm.

    Returns
    -------
    cluster_cube
    model
    probability_cube
    """

    probability_cube = None

    if algorithm == "minibatch_kmeans":

        cluster_cube, model = minibatch_kmeans(
            analysis_cube,
            n_clusters=n_clusters,
            mask=film_mask,
            batch_size=BATCH_SIZE,
            random_state=RANDOM_STATE,
        )

    elif algorithm == "kmeans":

        cluster_cube, model = kmeans(
            analysis_cube,
            n_clusters=n_clusters,
            mask=film_mask,
            max_fit_pixels=MAX_FIT_PIXELS,
            random_state=RANDOM_STATE,
        )

    elif algorithm == "gaussian_mixture":

        if SAVE_GMM_PROBABILITIES:

            (
                cluster_cube,
                model,
                probability_cube,
            ) = gaussian_mixture(
                analysis_cube,
                n_components=n_clusters,
                mask=film_mask,
                max_fit_pixels=MAX_GMM_FIT_PIXELS,
                random_state=RANDOM_STATE,
                return_probabilities=True,
            )

        else:

            cluster_cube, model = gaussian_mixture(
                analysis_cube,
                n_components=n_clusters,
                mask=film_mask,
                max_fit_pixels=MAX_GMM_FIT_PIXELS,
                random_state=RANDOM_STATE,
            )

    elif algorithm == "dbscan":

        cluster_cube, model = dbscan(
            analysis_cube,
            eps=0.5,
            min_samples=10,
            mask=film_mask,
            max_samples=MAX_DBSCAN_PIXELS,
        )

    else:

        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    return (
        cluster_cube,
        model,
        probability_cube,
    )


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main():

    cfg = load_config(CONFIG_FILE)

    # --------------------------------------------------------
    # Input and output
    # --------------------------------------------------------

    hdr_path = Path(
        cfg["input"]["hdr_file"]
    )

    if not hdr_path.exists():
        raise FileNotFoundError(
            f"Input HDR not found: {hdr_path}"
        )

    output_root = Path(
        cfg["output"]["root_folder"]
    )

    output_dir = (
        output_root
        / hdr_path.stem
        / "clustering"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n======================================")
    print("CuS-ZnS hyperspectral clustering")
    print("======================================")

    print(
        "Normalisation methods:",
        NORMALIZATION_METHODS,
    )

    print(
        "Algorithms:",
        ALGORITHMS,
    )

    print(
        "Cluster counts:",
        K_VALUES,
    )

    # --------------------------------------------------------
    # Load ENVI cube
    # --------------------------------------------------------

    print("\nLoading ENVI cube...")

    raw_cube = ENVIReader(
        str(hdr_path)
    ).read()

    print(
        "Original shape:",
        raw_cube.data.shape,
    )

    wavelengths = np.asarray(
        raw_cube.wavelengths,
        dtype=float,
    )

    print(
        f"Wavelength range: "
        f"{wavelengths.min():.2f}–"
        f"{wavelengths.max():.2f} nm"
    )

    # --------------------------------------------------------
    # Reflectance scaling
    # --------------------------------------------------------

    scaling_cfg = cfg.get(
        "intensity_scaling",
        {},
    )

    if scaling_cfg.get(
        "read_from_hdr",
        True,
    ):

        scale_factor = read_reflectance_scale_factor(
            hdr_path
        )

    else:

        scale_factor = float(
            scaling_cfg["manual_factor"]
        )

    if (
        not np.isfinite(scale_factor)
        or scale_factor <= 0
    ):
        raise ValueError(
            "Reflectance scale factor must be positive."
        )

    data = (
        raw_cube.data.astype(np.float32)
        / scale_factor
    )

    print(
        f"Reflectance scale factor: {scale_factor:g}"
    )

    # --------------------------------------------------------
    # Spatial rotation
    # --------------------------------------------------------

    rotation_cfg = cfg.get(
        "rotation",
        {},
    )

    rotate_180 = rotation_cfg.get(
        "rotate_cube_180",
        False,
    )

    if rotate_180:

        data = np.rot90(
            data,
            k=2,
            axes=(0, 1),
        )

        print(
            "Applied 180-degree spatial rotation."
        )

    # --------------------------------------------------------
    # Circular film mask
    # --------------------------------------------------------

    height, width, bands = data.shape

    film_cfg = cfg["film_mask"]

    film_center = tuple(
        film_cfg["center_pixel_xy"]
    )

    film = circular_mask(
        (height, width),
        film_center,
        float(film_cfg["radius_pixels"]),
    )

    print(
        "Pixels inside circular film mask:",
        int(film.sum()),
    )

    # --------------------------------------------------------
    # Wavelength selection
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

    selected_wavelengths = wavelengths[
        band_mask
    ]

    if selected_wavelengths.size < 2:
        raise ValueError(
            "Fewer than two wavelengths selected."
        )

    selected_data = data[:, :, band_mask]

    print(
        f"Selected wavelength range: "
        f"{selected_wavelengths.min():.2f}–"
        f"{selected_wavelengths.max():.2f} nm"
    )

    print(
        "Selected number of bands:",
        selected_data.shape[2],
    )

    # --------------------------------------------------------
    # Build original reflectance cube
    # --------------------------------------------------------

    selected_data = np.where(
        film[:, :, np.newaxis],
        selected_data,
        np.nan,
    )

    raw_analysis_cube = HyperspectralCube(
        data=selected_data,
        wavelengths=selected_wavelengths,
        metadata=raw_cube.metadata.copy(),
    )

    # --------------------------------------------------------
    # Prepare normalised analysis cubes
    # --------------------------------------------------------

    analysis_variants = {}

    for normalization in NORMALIZATION_METHODS:

        print(
            f"\nPreparing spectra: {normalization}"
        )

        normalised_data = normalize_spectra(
            selected_data,
            method=normalization,
        )

        analysis_cube = HyperspectralCube(
            data=normalised_data,
            wavelengths=selected_wavelengths,
            metadata=raw_cube.metadata.copy(),
        )

        X, valid_mask = _prepare_spectra(
            analysis_cube,
            mask=film,
        )

        if len(X) == 0:
            raise ValueError(
                f"No valid pixels for {normalization}."
            )

        analysis_variants[normalization] = {
            "cube": analysis_cube,
            "X": X,
            "valid_mask": valid_mask,
        }

        print(
            f"{normalization}: "
            f"{len(X):,} valid pixels; "
            f"{X.shape[1]} spectral features"
        )

        # Save normalised cube.
        np.save(
            output_dir
            / f"spectra_{normalization}.npy",
            normalised_data,
        )

        # Save method-specific valid pixel mask.
        np.save(
            output_dir
            / f"valid_pixel_mask_{normalization}.npy",
            valid_mask,
        )

    # --------------------------------------------------------
    # Save input information
    # --------------------------------------------------------

    np.save(
        output_dir / "selected_wavelengths.npy",
        selected_wavelengths,
    )

    np.save(
        output_dir / "film_mask.npy",
        film,
    )

    # --------------------------------------------------------
    # Run clustering
    # --------------------------------------------------------

    evaluation_records = []

    for normalization in NORMALIZATION_METHODS:

        variant = analysis_variants[normalization]

        analysis_cube = variant["cube"]
        X = variant["X"]
        valid_mask = variant["valid_mask"]

        print("\n======================================")
        print(
            f"Normalisation: {normalization}"
        )
        print("======================================")

        for algorithm in ALGORITHMS:

            print("\n--------------------------------------")
            print(
                f"Algorithm: {algorithm}"
            )
            print("--------------------------------------")

            if algorithm in (
                "minibatch_kmeans",
                "kmeans",
                "gaussian_mixture",
            ):

                cluster_counts = K_VALUES

            elif algorithm == "dbscan":

                cluster_counts = [None]

            else:

                raise ValueError(
                    f"Unsupported algorithm: {algorithm}"
                )

            for n_clusters in cluster_counts:

                if n_clusters is None:

                    run_name = (
                        f"{normalization}_{algorithm}"
                    )

                else:

                    run_name = (
                        f"{normalization}_{algorithm}"
                        f"_k{n_clusters}"
                    )

                print(
                    f"\nRunning: {run_name}"
                )

                run_dir = (
                    output_dir / run_name
                )

                run_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                # ------------------------------------------
                # Fit model
                # ------------------------------------------

                (
                    cluster_cube,
                    model,
                    probability_cube,
                ) = run_clustering(
                    algorithm=algorithm,
                    analysis_cube=analysis_cube,
                    film_mask=film,
                    n_clusters=n_clusters,
                )

                # ------------------------------------------
                # Cluster labels
                # ------------------------------------------

                labels = cluster_cube.data[:, :, 0]

                np.save(
                    run_dir / "cluster_labels.npy",
                    labels,
                )

                save_cluster_map(
                    labels,
                    run_dir / "cluster_map.png",
                    title=run_name,
                )

                # ------------------------------------------
                # Cluster statistics
                # ------------------------------------------

                # IMPORTANT:
                # Use the original reflectance cube here.
                # This keeps the mean spectra in physical
                # reflectance units.
                statistics = cluster_statistics(
                    raw_analysis_cube,
                    cluster_cube,
                )

                population_df = save_cluster_statistics(
                    statistics,
                    run_dir / "cluster_population.csv",
                )

                print(
                    population_df.to_string(index=False)
                )

                # ------------------------------------------
                # Mean reflectance spectra
                # ------------------------------------------

                save_mean_spectra(
                    selected_wavelengths,
                    statistics,
                    run_dir / "cluster_mean_spectra.png",
                    title=(
                        f"Mean reflectance spectra: "
                        f"{run_name}"
                    ),
                )

                # ------------------------------------------
                # Evaluation metrics
                # ------------------------------------------

                try:

                    metrics = evaluate_clustering(
                        X,
                        labels[valid_mask],
                        max_samples=MAX_EVALUATION_PIXELS,
                        random_state=RANDOM_STATE,
                    )

                    metrics["normalization"] = normalization
                    metrics["algorithm"] = algorithm
                    metrics["run"] = run_name

                    if hasattr(model, "inertia_"):

                        metrics["inertia"] = float(
                            model.inertia_
                        )

                    evaluation_records.append(
                        metrics
                    )

                    print("\nEvaluation:")

                    for key, value in metrics.items():
                        print(
                            f"{key}: {value}"
                        )

                except ValueError as error:

                    print(
                        "Evaluation metrics unavailable:",
                        error,
                    )

                # ------------------------------------------
                # GMM probability maps
                # ------------------------------------------

                if probability_cube is not None:

                    save_probability_maps(
                        probability_cube,
                        run_dir,
                    )

                    np.save(
                        run_dir / "gmm_probabilities.npy",
                        probability_cube.data,
                    )

    # --------------------------------------------------------
    # Save combined evaluation results
    # --------------------------------------------------------

    if evaluation_records:

        evaluation_df = pd.DataFrame(
            evaluation_records
        )

        evaluation_df.to_csv(
            output_dir / "clustering_evaluation.csv",
            index=False,
        )

        print("\nCombined evaluation:")
        print(
            evaluation_df.to_string(index=False)
        )

    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    print("\n======================================")
    print("Clustering analysis completed.")
    print("Results saved to:", output_dir)
    print("======================================")


if __name__ == "__main__":
    main()
