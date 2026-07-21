"""
Generate a small synthetic ENVI hyperspectral cube for testing.

This script creates:
    cube1.bil
    cube1.hdr

The dataset is intentionally small so that it is suitable for
unit tests and GitHub Actions.

Author: HyperspectralSpy
"""

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

LINES = 20
SAMPLES = 30
BANDS = 10

OUTPUT_DIR = Path(__file__).parent

HDR_FILE = OUTPUT_DIR / "cube1.hdr"
BIL_FILE = OUTPUT_DIR / "cube1.bil"

WAVELENGTHS = np.linspace(400, 850, BANDS)


# ---------------------------------------------------------------------
# Create synthetic cube
# ---------------------------------------------------------------------

cube = np.zeros((LINES, SAMPLES, BANDS), dtype=np.uint16)

# Spatial gradients
x = np.linspace(0, 200, SAMPLES)
y = np.linspace(0, 100, LINES)

X, Y = np.meshgrid(x, y)

# Four spectral signatures
spectra = np.array(
    [
        [100, 120, 140, 180, 240, 320, 420, 520, 640, 760],
        [760, 700, 640, 560, 480, 400, 320, 240, 180, 120],
        [150, 180, 260, 380, 520, 640, 620, 500, 340, 220],
        [500, 520, 540, 560, 580, 600, 620, 640, 660, 680],
    ],
    dtype=np.float32,
)

half_y = LINES // 2
half_x = SAMPLES // 2

for band in range(BANDS):

    cube[:half_y, :half_x, band] = spectra[0, band] + X[:half_y, :half_x] + Y[:half_y, :half_x]

    cube[:half_y, half_x:, band] = spectra[1, band] + X[:half_y, half_x:] + Y[:half_y, half_x:]

    cube[half_y:, :half_x, band] = spectra[2, band] + X[half_y:, :half_x] + Y[half_y:, :half_x]

    cube[half_y:, half_x:, band] = spectra[3, band] + X[half_y:, half_x:] + Y[half_y:, half_x:]

cube = cube.astype(np.uint16)


# ---------------------------------------------------------------------
# Write BIL file
# ---------------------------------------------------------------------

# ENVI BIL order:
# line -> band -> sample

cube.transpose(0, 2, 1).tofile(BIL_FILE)


# ---------------------------------------------------------------------
# Write HDR file
# ---------------------------------------------------------------------

header = f"""ENVI
samples = {SAMPLES}
lines = {LINES}
bands = {BANDS}
header offset = 0
file type = ENVI Standard
data type = 12
interleave = bil
byte order = 0
wavelength units = nm
wavelength = {{
"""

header += ",\n".join(f"{w:.1f}" for w in WAVELENGTHS)

header += "\n}\n"

HDR_FILE.write_text(header)

print(f"Generated: {HDR_FILE}")
print(f"Generated: {BIL_FILE}")
print(f"Cube shape: {cube.shape}")
print(f"Data type : {cube.dtype}")
