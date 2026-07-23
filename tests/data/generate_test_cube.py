"""
Generate a synthetic hyperspectral benchmark dataset for HyperspectralSpy.

This script creates a deterministic hyperspectral scene suitable for:

- IO testing
- Visualization
- Preprocessing
- PCA / ICA / NMF
- Clustering
- Integration tests

Generated files
---------------
cube1.bil
cube1.hdr
cube1_labels.npy
cube1_rgb.png

Author
------
HyperspectralSpy
"""

from pathlib import Path

import numpy as np

from scipy.ndimage import gaussian_filter

import matplotlib.pyplot as plt

# =============================================================================
# Configuration
# =============================================================================

RANDOM_SEED = 42

LINES = 300
SAMPLES = 300
BANDS = 150

OUTPUT_DIR = Path(__file__).parent

HDR_FILE = OUTPUT_DIR / "cube1.hdr"
BIL_FILE = OUTPUT_DIR / "cube1.bil"
LABEL_FILE = OUTPUT_DIR / "cube1_labels.npy"
RGB_FILE = OUTPUT_DIR / "cube1_rgb.png"

WAVELENGTHS = np.linspace(400, 1000, BANDS)

np.random.seed(RANDOM_SEED)

# =============================================================================
# Material Spectra
# =============================================================================

def gaussian(x, center, width, depth):
    """Gaussian absorption feature."""
    return depth * np.exp(-0.5 * ((x - center) / width) ** 2)

def create_material_library():
    """
    Create deterministic material spectra.
    """

    wl = WAVELENGTHS

    spectra = []

    # -----------------------------------------------------------------
    # Material 0
    # Background
    # -----------------------------------------------------------------

    background = np.full_like(wl, 250.0)

    spectra.append(background)

    # -----------------------------------------------------------------
    # Material 1
    # Increasing reflectance
    # -----------------------------------------------------------------

    material1 = 120 + 0.9 * (wl - 400)

    spectra.append(material1)

    # -----------------------------------------------------------------
    # Material 2
    # Gaussian absorption
    # -----------------------------------------------------------------

    material2 = (
        500
        - gaussian(wl, 620, 30, 180)
    )

    spectra.append(material2)

    # -----------------------------------------------------------------
    # Material 3
    # Double absorption
    # -----------------------------------------------------------------

    material3 = (
        650
        - gaussian(wl, 550, 25, 140)
        - gaussian(wl, 820, 40, 220)
    )

    spectra.append(material3)

    # -----------------------------------------------------------------
    # Material 4
    # Vegetation-like
    # -----------------------------------------------------------------

    material4 = (
        120
        + 650
        / (1 + np.exp(-(wl - 700) / 18))
    )

    spectra.append(material4)

    # -----------------------------------------------------------------
    # Material 5
    # Metallic
    # -----------------------------------------------------------------

    material5 = 420 + 20 * np.sin(wl / 30)

    spectra.append(material5)

    return np.asarray(spectra)

# =============================================================================
# Scene Generation
# =============================================================================

def create_scene():
    """
    Create a deterministic scene with several objects.
    """

    labels = np.zeros(
        (LINES, SAMPLES),
        dtype=np.uint8,
    )

    yy, xx = np.mgrid[:LINES, :SAMPLES]

    #
    # Rectangle
    #

    labels[
        40:140,
        30:120,
    ] = 1

    #
    # Circle
    #

    mask = (
        (xx - 220) ** 2
        + (yy - 80) ** 2
    ) < 45 ** 2

    labels[mask] = 2

    #
    # Ellipse
    #

    mask = (
        ((xx - 210) / 55) ** 2
        + ((yy - 220) / 30) ** 2
    ) < 1

    labels[mask] = 3

    #
    # Diagonal stripe
    #

    stripe = np.abs(xx - yy) < 12

    labels[stripe] = 4

    #
    # Triangle
    #

    for y in range(170, 260):

        width = y - 170

        x0 = 40

        labels[
            y,
            x0:x0 + width,
        ] = 5

    return labels


# =============================================================================
# Cube Construction
# =============================================================================

def create_cube(
    labels,
    spectra,
):
    """
    Convert label image into hyperspectral cube.
    """

    cube = np.zeros(
        (
            LINES,
            SAMPLES,
            BANDS,
        ),
        dtype=np.float32,
    )

    for material in range(
        spectra.shape[0]
    ):

        cube[
            labels == material
        ] = spectra[material]

    return cube

# =============================================================================
# Mixed Pixels
# =============================================================================

def add_mixed_pixels(
    cube,
    labels,
    sigma=2.0,
):
    """
    Blend neighbouring materials to simulate mixed pixels.
    """

    n_materials = labels.max() + 1

    probability_maps = []

    for material in range(n_materials):

        mask = (labels == material).astype(float)

        mask = gaussian_filter(mask, sigma=sigma)

        probability_maps.append(mask)

    probability_maps = np.stack(probability_maps)

    probability_maps /= (
        probability_maps.sum(axis=0) + 1e-8
    )

    spectra = create_material_library()

    mixed_cube = np.zeros_like(cube)

    for material in range(n_materials):

        mixed_cube += (
            probability_maps[material][..., None]
            * spectra[material]
        )

    return mixed_cube

# =============================================================================
# Illumination
# =============================================================================

def apply_illumination(
    cube,
):
    """
    Apply smooth illumination gradient.
    """

    yy, xx = np.mgrid[:LINES, :SAMPLES]

    illumination = (
        0.85
        + 0.15 * xx / SAMPLES
        + 0.10 * yy / LINES
    )

    cube *= illumination[..., None]

    return cube

 # =============================================================================
# Sensor Noise
# =============================================================================

def add_sensor_noise(
    cube,
    sigma=5,
):
    """
    Add Gaussian sensor noise.
    """

    noise = np.random.normal(
        0,
        sigma,
        cube.shape,
    )

    cube += noise

    return cube

# =============================================================================
# Dead Pixels
# =============================================================================

def add_dead_pixels(
    cube,
    fraction=0.001,
):
    """
    Add dead pixels.
    """

    n_pixels = LINES * SAMPLES

    n_dead = int(
        fraction * n_pixels
    )

    ys = np.random.randint(
        0,
        LINES,
        n_dead,
    )

    xs = np.random.randint(
        0,
        SAMPLES,
        n_dead,
    )

    cube[
        ys,
        xs,
        :
    ] = 0

    return cube

# =============================================================================
# Hot Pixels
# =============================================================================

def add_hot_pixels(
    cube,
    fraction=0.0005,
):
    """
    Add saturated pixels.
    """

    n_pixels = LINES * SAMPLES

    n_hot = int(
        fraction * n_pixels
    )

    ys = np.random.randint(
        0,
        LINES,
        n_hot,
    )

    xs = np.random.randint(
        0,
        SAMPLES,
        n_hot,
    )

    cube[
        ys,
        xs,
        :
    ] = 4000

    return cube

# =============================================================================
# Export Utilities
# =============================================================================

def write_envi(
    cube,
    wavelengths,
):
    """
    Write the hyperspectral cube to ENVI BIL format.
    """

    cube.transpose(0, 2, 1).tofile(BIL_FILE)

    header = f"""ENVI
description = {{HyperspectralSpy Synthetic Benchmark Dataset}}
samples = {SAMPLES}
lines = {LINES}
bands = {BANDS}
header offset = 0
file type = ENVI Standard
data type = 12
interleave = bil
byte order = 0
sensor type = HyperspectralSpy Synthetic
wavelength units = nm
wavelength = {{
"""

    header += ",\n".join(f"{w:.2f}" for w in wavelengths)

    header += "\n}\n"

    HDR_FILE.write_text(header)

    print(f"✓ Saved {HDR_FILE.name}")
    print(f"✓ Saved {BIL_FILE.name}")

MATERIAL_FILE = OUTPUT_DIR / "cube1_materials.npy"

def save_labels(labels):
    """
    Save the ground-truth label map.
    """

    np.save(LABEL_FILE, labels)

    print(f"✓ Saved {LABEL_FILE.name}")


def save_material_library(
    spectra,
):
    """
    Save the material spectra.
    """

    np.save(
        MATERIAL_FILE,
        spectra,
    )

    print(f"✓ Saved {MATERIAL_FILE.name}")

def nearest_band(
    wavelength,
    ):
    return np.argmin(
        np.abs(
            WAVELENGTHS - wavelength
        )
    )

def save_rgb_preview(
    cube,
):
    """
    Save an RGB preview image.
    """

    r = nearest_band(650)
    g = nearest_band(550)
    b = nearest_band(450)

    rgb = np.stack(
        [
            cube[:, :, r],
            cube[:, :, g],
            cube[:, :, b],
        ],
        axis=-1,
    )

    rgb = rgb.astype(float)

    rgb -= rgb.min()

    rgb /= rgb.max()

    plt.figure(figsize=(8, 8))

    plt.imshow(rgb)

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        RGB_FILE,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"✓ Saved {RGB_FILE.name}")

def main():

    spectra = create_material_library()

    labels = create_scene()

    cube = create_cube(
        labels,
        spectra,
    )

    cube = add_mixed_pixels(
        cube,
        labels,
    )

    cube = apply_illumination(
        cube,
    )

    cube = add_sensor_noise(
        cube,
    )

    cube = add_dead_pixels(
        cube,
    )

    cube = add_hot_pixels(
        cube,
    )

    cube = np.clip(
        cube,
        0,
        4095,
    ).astype(np.uint16)

    write_envi(
        cube,
        WAVELENGTHS,
    )

    save_labels(
        labels,
    )

    save_material_library(
        spectra,
    )

    save_rgb_preview(
        cube,
    )

    print()

    print("=====================================")
    print("Synthetic benchmark generated")
    print("=====================================")
    print(f"Cube shape : {cube.shape}")
    print(f"Materials  : {len(spectra)}")
    print(f"Data type  : {cube.dtype}")
if __name__ == "__main__":
    main()