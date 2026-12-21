
from pathlib import Path
import re

import numpy as np
import matplotlib.pyplot as plt

from hyperspectralspy.io import ENVIReader
from hyperspectralspy import HyperspectralCube


# ==================================================
# 1. CONFIGURATION
# ==================================================

input_hdr = Path("data\\Combi-cuzn4-1min-specular_transmission.hdr")

# Rotate sample by 180 degrees
ROTATE_180 = True

# Circular film coordinates on the rotated image
circle_center = (437, 465)  # (x, y), pixels
circle_radius = 342        # pixels

# Spectral integration range
wl_min = 300    
wl_max = 1000

# Scale bar length in physical units
scale_bar_mm = 5.0

# Interpret HDR pixel size as metres
HDR_PIXEL_SIZE_UNIT = "m"

# Fixed colour bar limits for every plot
COLOR_MIN = 1e3
COLOR_MAX = 10.0e6
# ==================================================
# 2. CREATE OUTPUT DIRECTORY
# ==================================================

# Example:
# results/Combi-cuzn4-1min-specular/

output_dir = Path("results") / input_hdr.stem
output_dir.mkdir(parents=True, exist_ok=True)

output_image = output_dir / (
    f"integrated_intensity_{wl_min}_{wl_max}nm.png"
)

output_array = output_dir / (
    f"integrated_intensity_{wl_min}_{wl_max}nm.npy"
)


# ==================================================
# 3. READ SPATIAL CALIBRATION FROM HDR
# ==================================================

def read_pixel_size_from_hdr(hdr_path):

    text = hdr_path.read_text(encoding="utf-8")

    match = re.search(
        r"^\s*pixel size\s*=\s*([0-9.eE+-]+)",
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if match is None:
        raise ValueError(
            "Could not find 'pixel size' in the HDR file."
        )

    pixel_size = float(match.group(1))

    if HDR_PIXEL_SIZE_UNIT == "m":
        pixel_size_mm = pixel_size * 1000

    elif HDR_PIXEL_SIZE_UNIT == "mm":
        pixel_size_mm = pixel_size

    elif HDR_PIXEL_SIZE_UNIT == "um":
        pixel_size_mm = pixel_size / 1000

    else:
        raise ValueError(
            "Unsupported pixel size unit."
        )

    return pixel_size_mm


pixel_size_mm = read_pixel_size_from_hdr(input_hdr)

print(f"Pixel size: {pixel_size_mm:.6f} mm/pixel")
print(f"Pixel size: {pixel_size_mm * 1000:.2f} um/pixel")


# ==================================================
# 4. LOAD HYPERSPECTRAL CUBE
# ==================================================

cube = ENVIReader(str(input_hdr)).read()

print("\nOriginal cube shape:", cube.data.shape)

print(
    "Wavelength range:",
    cube.wavelengths.min(),
    "-",
    cube.wavelengths.max(),
    "nm"
)


# ==================================================
# 5. ROTATE SAMPLE
# ==================================================

if ROTATE_180:

    rotated_data = np.rot90(
        cube.data,
        k=2,
        axes=(0, 1)
    )

else:

    rotated_data = cube.data


rotated_cube = HyperspectralCube(
    data=rotated_data,
    wavelengths=cube.wavelengths.copy(),
    metadata=cube.metadata.copy()
)


# ==================================================
# 6. CREATE CIRCULAR MASK
# ==================================================

def create_circular_mask(shape, center, radius):

    height, width = shape

    y, x = np.ogrid[:height, :width]

    cx, cy = center

    mask = (
        (x - cx)**2 +
        (y - cy)**2
    ) <= radius**2

    return mask


mask = create_circular_mask(
    shape=rotated_cube.data.shape[:2],
    center=circle_center,
    radius=circle_radius
)


# ==================================================
# 7. SELECT WAVELENGTH RANGE
# ==================================================

wavelengths = rotated_cube.wavelengths

spectral_mask = (
    (wavelengths >= wl_min) &
    (wavelengths <= wl_max)
)

selected_wavelengths = wavelengths[spectral_mask]

if len(selected_wavelengths) < 2:
    raise ValueError(
        "At least two spectral bands are required for integration."
    )

selected_data = rotated_cube.data[:, :, spectral_mask]


# ==================================================
# 8. INTEGRATE SPECTRAL INTENSITY
# ==================================================

# No smoothing, filtering, or spatial averaging is applied.

integrated_map = np.trapezoid(
    selected_data.astype(np.float32),
    x=selected_wavelengths,
    axis=2
)


# ==================================================
# 9. APPLY CIRCULAR MASK
# ==================================================
integrated_map_masked = np.where(
    mask,
    integrated_map,
    np.nan
)


# ==================================================
# 10. SAVE NUMERICAL DATA
# ==================================================

np.save(
    output_array,
    integrated_map_masked
)

print("\nSaved numerical data:", output_array)


# ==================================================
# 11. PHYSICAL IMAGE COORDINATES
# ==================================================

height, width = integrated_map_masked.shape

# Convert image dimensions from pixels to millimetres.
extent = [
    0,
    width * pixel_size_mm,
    height * pixel_size_mm,
    0
]


# ==================================================
# 12. PLOT INTEGRATED INTENSITY MAP
# ==================================================


fig, ax = plt.subplots(figsize=(9, 8))

im = ax.imshow(
    integrated_map_masked,
    cmap="inferno",
    extent=extent,
    origin="upper",
    interpolation="nearest",
    aspect="equal",
    vmin=COLOR_MIN,
    vmax=COLOR_MAX
)

cbar = fig.colorbar(
    im,
    ax=ax,
    fraction=0.046,
    pad=0.04,

)

cbar.set_label(
    "Integrated intensity (raw units × nm)",
    fontsize=11
)

ax.set_title(
    f"Integrated Intensity ({wl_min}–{wl_max} nm)",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("X position (mm)", fontsize=12)
ax.set_ylabel("Y position (mm)", fontsize=12)


# ==================================================
# 13. ADD PHYSICAL SCALE BAR
# ==================================================

# Scale bar length is specified in mm, not pixels.

scale_bar_pixels = scale_bar_mm / pixel_size_mm

# Place scale bar near the bottom-left of the image.
x_start_mm = 3.0
y_position_mm = height * pixel_size_mm - 4.0

x_end_mm = x_start_mm + scale_bar_mm

ax.plot(
    [x_start_mm, x_end_mm],
    [y_position_mm, y_position_mm],
    color="white",
    linewidth=4,
    solid_capstyle="butt"
)

ax.text(
    (x_start_mm + x_end_mm) / 2,
    y_position_mm - 1.0,
    f"{scale_bar_mm:g} mm",
    color="white",
    fontsize=11,
    ha="center",
    va="bottom",
    fontweight="bold"
)


# ==================================================
# 14. SAVE FIGURE
# ==================================================

fig.tight_layout()

fig.savefig(
    output_image,
    dpi=300,
    bbox_inches="tight"
)

print("\nSaved image:", output_image)

#plt.show()

plt.close(fig)


# ==================================================
# 15. SUMMARY
# ==================================================

print("\nAnalysis completed.")
print("------------------------------")
print("Input file:", input_hdr.name)
print("Rotation:", "180 degrees" if ROTATE_180 else "None")
print("Wavelength range:", f"{wl_min}-{wl_max} nm")
print("Pixel calibration:", f"{pixel_size_mm:.6f} mm/pixel")
print("Scale bar:", f"{scale_bar_mm} mm")
print("Image dimensions:", f"{width} x {height} pixels")
print("Output folder:", output_dir.resolve())
