
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import TwoSlopeNorm
from sklearn.decomposition import PCA

from hyperspectralspy.io import ENVIReader


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must contain a dictionary.")

    return config


# ============================================================
# INPUT METADATA
# ============================================================

def read_reflectance_scale_factor(hdr_path: Path) -> float:
    """Read the ENVI reflectance scale factor from the HDR file."""

    text = hdr_path.read_text(encoding="utf-8", errors="replace")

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
        "Reflectance scale factor was not found in the HDR file."
    )


# ============================================================
# SPATIAL MASK
# ============================================================

def circular_mask(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    radius_px: float,
) -> np.ndarray:
    """Create a circular mask using image coordinates (x, y)."""

    height, width = shape
    cx, cy = center_xy

    y, x = np.ogrid[:height, :width]

    return (
        (x - cx) ** 2 + (y - cy) ** 2
    ) <= radius_px ** 2


# ============================================================
# PCA PREPARATION
# ============================================================

def prepare_pca_data(
    data: np.ndarray,
    wavelengths: np.ndarray,
    film_mask: np.ndarray,
    wavelength_min: float,
    wavelength_max: float,
):
    """
    Prepare hyperspectral data for PCA.

    Input cube shape:
        (lines, samples, bands)

    PCA input shape:
        (valid_pixels, selected_bands)

    Pixels outside the film mask are excluded.
    Pixels containing non-finite values in any selected band
    are also excluded.
    """

    band_mask = (
        (wavelengths >= wavelength_min)
        & (wavelengths <= wavelength_max)
    )

    selected_wavelengths = wavelengths[band_mask]

    if selected_wavelengths.size < 2:
        raise ValueError(
            "The selected wavelength range contains fewer than "
            "two spectral bands."
        )

    selected_data = data[:, :, band_mask].astype(
        np.float64,
        copy=False,
    )

    height, width, n_bands = selected_data.shape

    X_all = selected_data.reshape(-1, n_bands)

    spatial_mask = film_mask.reshape(-1)

    finite_mask = np.all(np.isfinite(X_all), axis=1)

    valid_mask = spatial_mask & finite_mask

    X = X_all[valid_mask]

    if X.shape[0] < 2:
        raise ValueError(
            "Insufficient valid pixels for PCA."
        )

    if X.shape[1] < 2:
        raise ValueError(
            "At least two spectral bands are required for PCA."
        )

    print("\nPCA input:")
    print(f"  Image dimensions: {height} × {width}")
    print(f"  Selected bands: {n_bands}")
    print(f"  Valid pixels: {X.shape[0]:,}")
    print(f"  Excluded pixels: {X_all.shape[0] - X.shape[0]:,}")
    print(
        f"  Wavelength range: "
        f"{selected_wavelengths.min():.2f}–"
        f"{selected_wavelengths.max():.2f} nm"
    )

    return (
        X,
        valid_mask,
        selected_data,
        selected_wavelengths,
    )


# ============================================================
# PCA MODEL
# ============================================================

def perform_pca(
    X: np.ndarray,
    n_components: int,
    random_state: int | None = 42,
):
    """Fit PCA to the valid pixel spectra."""

    maximum_components = min(X.shape)

    if not 1 <= n_components <= maximum_components:
        raise ValueError(
            f"n_components must be between 1 and "
            f"{maximum_components}."
        )

    model = PCA(
        n_components=n_components,
        svd_solver="full",
        whiten=False,
    )

    scores = model.fit_transform(X)

    print("\nPCA completed.")
    print(f"  Components: {n_components}")
    print(
        "  Total explained variance: "
        f"{model.explained_variance_ratio_.sum() * 100:.2f}%"
    )

    return model, scores


# ============================================================
# OUTPUT HELPERS
# ============================================================

def save_variance_analysis(
    model: PCA,
    output_dir: Path,
):
    """Save explained variance and generate variance plots."""

    explained = model.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    components = np.arange(1, len(explained) + 1)

    table = pd.DataFrame({
        "Component": components,
        "Explained_variance": explained,
        "Explained_variance_percent": explained * 100,
        "Cumulative_variance": cumulative,
        "Cumulative_variance_percent": cumulative * 100,
        "Eigenvalue": model.explained_variance_,
    })

    table.to_csv(
        output_dir / "pca_explained_variance.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        components,
        explained * 100,
        label="Individual explained variance",
    )

    ax.plot(
        components,
        cumulative * 100,
        marker="o",
        linewidth=2,
        label="Cumulative explained variance",
    )

    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA explained variance")
    ax.set_xticks(components)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_dir / "pca_explained_variance.png",
        dpi=300,
    )
    plt.close(fig)

    return table


def save_loading_spectra(
    model: PCA,
    wavelengths: np.ndarray,
    output_dir: Path,
):
    """Save PCA loading spectra and plots."""

    loadings = model.components_

    columns = {
        "Wavelength_nm": wavelengths,
    }

    for i in range(loadings.shape[0]):
        columns[f"PC{i + 1}"] = loadings[i]

    loading_table = pd.DataFrame(columns)

    loading_table.to_csv(
        output_dir / "pca_loadings.csv",
        index=False,
    )

    n_components = loadings.shape[0]

    fig, axes = plt.subplots(
        n_components,
        1,
        figsize=(10, max(3.0, 2.8 * n_components)),
        sharex=True,
    )

    if n_components == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(
            wavelengths,
            loadings[i],
            linewidth=1.5,
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8,
            linestyle="--",
        )

        ax.set_ylabel(f"PC{i + 1} loading")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Wavelength (nm)")

    fig.suptitle("PCA loading spectra")
    fig.tight_layout()

    fig.savefig(
        output_dir / "pca_loading_spectra.png",
        dpi=300,
    )
    plt.close(fig)

    return loading_table


# ============================================================
# PCA SCORE MAPS
# ============================================================

def make_score_maps(
    scores: np.ndarray,
    valid_mask: np.ndarray,
    image_shape: tuple[int, int],
    output_dir: Path,
):
    """Reconstruct spatial PCA score maps."""

    height, width = image_shape
    n_components = scores.shape[1]

    score_maps = np.full(
        (height * width, n_components),
        np.nan,
        dtype=np.float32,
    )

    score_maps[valid_mask] = scores.astype(np.float32)

    score_maps = score_maps.reshape(
        height,
        width,
        n_components,
    )

    np.save(
        output_dir / "pca_score_maps.npy",
        score_maps,
    )

    fig, axes = plt.subplots(
        1,
        n_components,
        figsize=(6 * n_components, 6),
        squeeze=False,
    )

    for i in range(n_components):
        score = score_maps[:, :, i]

        finite_values = score[np.isfinite(score)]

        limit = np.percentile(
            np.abs(finite_values),
            98,
        )

        if not np.isfinite(limit) or limit <= 0:
            limit = 1.0

        image = axes[0, i].imshow(
            score,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            origin="upper",
            interpolation="nearest",
        )

        axes[0, i].set_title(f"PC{i + 1} score map")
        axes[0, i].set_xlabel("Sample")
        axes[0, i].set_ylabel("Line")

        fig.colorbar(
            image,
            ax=axes[0, i],
            label=f"PC{i + 1} score",
            fraction=0.046,
            pad=0.04,
        )

    fig.suptitle("Spatial distribution of PCA scores")
    fig.tight_layout()

    fig.savefig(
        output_dir / "pca_score_maps.png",
        dpi=300,
    )
    plt.close(fig)

    return score_maps


# ============================================================
# PCA SCORE SCATTER PLOT
# ============================================================

def make_score_scatter(
    scores: np.ndarray,
    output_dir: Path,
    max_points: int = 30000,
    random_state: int = 42,
):
    """Plot PC1 against PC2 using a reproducible subsample."""

    if scores.shape[1] < 2:
        print("Skipping PC1 versus PC2 plot: fewer than two PCs.")
        return

    n_pixels = scores.shape[0]

    if n_pixels > max_points:
        rng = np.random.default_rng(random_state)

        selected = rng.choice(
            n_pixels,
            size=max_points,
            replace=False,
        )

        plotted_scores = scores[selected]
    else:
        plotted_scores = scores

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        plotted_scores[:, 0],
        plotted_scores[:, 1],
        s=3,
        alpha=0.25,
        rasterized=True,
    )

    ax.set_xlabel("PC1 score")
    ax.set_ylabel("PC2 score")
    ax.set_title("PCA score plot: PC1 versus PC2")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output_dir / "pca_PC1_PC2_scatter.png",
        dpi=300,
    )
    plt.close(fig)


# ============================================================
# SAVE PIXEL SCORES
# ============================================================

def save_pixel_scores(
    scores: np.ndarray,
    valid_mask: np.ndarray,
    image_shape: tuple[int, int],
    output_dir: Path,
):
    """Save valid-pixel scores with their image coordinates."""

    height, width = image_shape

    flat_indices = np.flatnonzero(valid_mask)

    rows, cols = np.unravel_index(
        flat_indices,
        (height, width),
    )

    table = pd.DataFrame({
        "Line_pixel": rows,
        "Sample_pixel": cols,
    })

    for i in range(scores.shape[1]):
        table[f"PC{i + 1}_score"] = scores[:, i]

    table.to_csv(
        output_dir / "pca_pixel_scores.csv",
        index=False,
    )


# ============================================================
# PCA RECONSTRUCTION
# ============================================================

def save_reconstruction_analysis(
    model: PCA,
    X: np.ndarray,
    scores: np.ndarray,
    wavelengths: np.ndarray,
    valid_mask: np.ndarray,
    selected_data: np.ndarray,
    image_shape: tuple[int, int],
    output_dir: Path,
    reconstruction_components: list[int],
):
    """
    Reconstruct spectra using selected numbers of PCs.

    Reconstruction is performed in the original reflectance
    scale, because PCA is fitted directly to calibrated
    reflectance without standardisation.
    """

    height, width, n_bands = selected_data.shape

    max_components = model.n_components_

    reconstruction_summary = []

    original_mean = np.mean(X, axis=0)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        wavelengths,
        original_mean,
        color="black",
        linewidth=2,
        label="Original mean spectrum",
    )

    rmse_maps = {}

    for n_pc in reconstruction_components:
        if not 1 <= n_pc <= max_components:
            print(
                f"Skipping reconstruction with {n_pc} PCs: "
                f"only {max_components} PCs were fitted."
            )
            continue
        # Retain only the first n_pc principal components.
        truncated_scores = np.zeros_like(scores)
        truncated_scores[:, :n_pc] = scores[:, :n_pc]
        reconstructed = model.inverse_transform(
            truncated_scores
        )
        residual = X - reconstructed
        pixel_rmse = np.sqrt(
            np.mean(residual ** 2, axis=1)
        )
        global_rmse = float(
            np.sqrt(np.mean(residual ** 2))
        )
        global_mae = float(
            np.mean(np.abs(residual))
        )
        reconstructed_mean = np.mean(
            reconstructed,
            axis=0,
        )
        ax.plot(
            wavelengths,
            reconstructed_mean,
            linewidth=1.3,
            label=f"Reconstruction: {n_pc} PCs",
        )
        rmse_map = np.full(
            height * width,
            np.nan,
            dtype=np.float32,
        )
        rmse_map[valid_mask] = pixel_rmse.astype(
            np.float32
        )
        rmse_map = rmse_map.reshape(height, width)
        rmse_maps[n_pc] = rmse_map
        reconstruction_summary.append({
            "Number_of_PCs": n_pc,
            "RMSE": global_rmse,
            "MAE": global_mae,
        })
        np.save(
            output_dir / f"pca_reconstruction_{n_pc}_PCs.npy",
            reconstructed.astype(np.float32),
        )
        np.save(
            output_dir / f"pca_reconstruction_RMSE_{n_pc}_PCs.npy",
            rmse_map,
        )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title("Mean reflectance reconstruction")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_dir / "pca_spectral_reconstruction.png",
        dpi=300,
    )
    plt.close(fig)

    if reconstruction_summary:
        pd.DataFrame(
            reconstruction_summary
        ).to_csv(
            output_dir / "pca_reconstruction_metrics.csv",
            index=False,
        )

    if rmse_maps:
        n_maps = len(rmse_maps)

        fig, axes = plt.subplots(
            1,
            n_maps,
            figsize=(6 * n_maps, 6),
            squeeze=False,
        )

        for ax, (n_pc, rmse_map) in zip(
            axes[0],
            rmse_maps.items(),
        ):
            image = ax.imshow(
                rmse_map,
                cmap="inferno",
                origin="upper",
                interpolation="nearest",
            )

            ax.set_title(f"Reconstruction RMSE: {n_pc} PCs")
            ax.set_xlabel("Sample")
            ax.set_ylabel("Line")

            fig.colorbar(
                image,
                ax=ax,
                label="Reflectance RMSE",
            )

        fig.tight_layout()
        fig.savefig(
            output_dir / "pca_reconstruction_RMSE_maps.png",
            dpi=300,
        )
        plt.close(fig)


# ============================================================
# MAIN WORKFLOW
# ============================================================

def main(config_path: Path):

    cfg = load_config(config_path)

    hdr_path = Path(cfg["input"]["hdr_file"])

    if not hdr_path.exists():
        raise FileNotFoundError(
            f"HDR file not found: {hdr_path}"
        )

    output_dir = (
        Path(cfg["output"]["root_folder"])
        / f"{hdr_path.stem}_PCA"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("CuS–ZnS HYPERSPECTRAL PCA ANALYSIS")
    print("=" * 65)

    # --------------------------------------------------------
    # Load ENVI cube
    # --------------------------------------------------------

    print("\nLoading hyperspectral cube...")

    cube = ENVIReader(str(hdr_path)).read()

    raw_data = cube.data.astype(np.float32)
    wavelengths = np.asarray(
        cube.wavelengths,
        dtype=np.float64,
    )

    print("Original cube shape:", raw_data.shape)

    # --------------------------------------------------------
    # Reflectance scaling
    # --------------------------------------------------------

    optical_mode = (
        cfg.get("optical_analysis", {})
        .get("mode", "reflection")
        .strip()
        .lower()
    )

    if optical_mode != "reflection":
        raise ValueError(
            "This PCA script is configured for reflection data. "
            "Please use a separate transmission configuration "
            "if analysing transmission."
        )

    scale_cfg = (
        cfg.get("optical_analysis", {})
        .get("reflection", {})
        .get("scale_factor", {})
    )

    if scale_cfg.get("read_from_hdr", True):
        scale_factor = read_reflectance_scale_factor(
            hdr_path
        )
    else:
        scale_factor = float(
            scale_cfg.get("manual_factor", 1.0)
        )

    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("Reflectance scale factor must be positive.")

    reflectance = raw_data / scale_factor

    print(f"Reflectance scale factor: {scale_factor:g}")

    # --------------------------------------------------------
    # Spatial rotation
    # --------------------------------------------------------

    rotation_cfg = cfg.get("rotation", {})

    if rotation_cfg.get("rotate_cube_180", False):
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

    film_mask = circular_mask(
        reflectance.shape[:2],
        tuple(film_cfg["center_pixel_xy"]),
        float(film_cfg["radius_pixels"]),
    )

    print(
        f"Film mask: {film_mask.sum():,} pixels"
    )

    # --------------------------------------------------------
    # Wavelength selection and PCA preparation
    # --------------------------------------------------------

    spectral_cfg = cfg["spectral"]

    wavelength_min = float(
        spectral_cfg["wavelength_min_nm"]
    )

    wavelength_max = float(
        spectral_cfg["wavelength_max_nm"]
    )

    (
        X,
        valid_mask,
        selected_data,
        selected_wavelengths,
    ) = prepare_pca_data(
        data=reflectance,
        wavelengths=wavelengths,
        film_mask=film_mask,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
    )

    image_shape = reflectance.shape[:2]

    # --------------------------------------------------------
    # PCA configuration
    # --------------------------------------------------------

    pca_cfg = cfg.get("pca_analysis", {})

    n_components = int(
        pca_cfg.get("n_components", 5)
    )

    random_state = int(
        pca_cfg.get("random_state", 42)
    )

    reconstruction_components = [
        int(value)
        for value in pca_cfg.get(
            "reconstruction_components",
            [1, 2, 3, 5],
        )
    ]

    # --------------------------------------------------------
    # Fit PCA
    # --------------------------------------------------------

    model, scores = perform_pca(
        X=X,
        n_components=n_components,
        random_state=random_state,
    )

    # --------------------------------------------------------
    # Save PCA model information
    # --------------------------------------------------------

    save_variance_analysis(
        model,
        output_dir,
    )

    save_loading_spectra(
        model,
        selected_wavelengths,
        output_dir,
    )

    # --------------------------------------------------------
    # Spatial score maps
    # --------------------------------------------------------

    make_score_maps(
        scores=scores,
        valid_mask=valid_mask,
        image_shape=image_shape,
        output_dir=output_dir,
    )

    # --------------------------------------------------------
    # PC1 versus PC2 scatter plot
    # --------------------------------------------------------

    make_score_scatter(
        scores=scores,
        output_dir=output_dir,
        max_points=int(
            pca_cfg.get("scatter_max_points", 30000)
        ),
        random_state=random_state,
    )

    # --------------------------------------------------------
    # Save pixel scores
    # --------------------------------------------------------

    save_pixel_scores(
        scores=scores,
        valid_mask=valid_mask,
        image_shape=image_shape,
        output_dir=output_dir,
    )

    # --------------------------------------------------------
    # Reconstruction analysis
    # --------------------------------------------------------

    save_reconstruction_analysis(
        model=model,
        X=X,
        scores=scores,
        wavelengths=selected_wavelengths,
        valid_mask=valid_mask,
        selected_data=selected_data,
        image_shape=image_shape,
        output_dir=output_dir,
        reconstruction_components=reconstruction_components,
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    np.savez_compressed(
        output_dir / "pca_model_parameters.npz",
        components=model.components_,
        mean=model.mean_,
        explained_variance=model.explained_variance_,
        explained_variance_ratio=model.explained_variance_ratio_,
        singular_values=model.singular_values_,
        wavelengths=selected_wavelengths,
    )

    print("\n" + "=" * 65)
    print("PCA ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nOutput directory:")
    print(output_dir.resolve())

    print("\nGenerated files:")
    for path in sorted(output_dir.iterdir()):
        print("  ", path.name)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="PCA analysis of CuS–ZnS hyperspectral data."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the YAML configuration file.",
    )

    args = parser.parse_args()

    main(args.config)
