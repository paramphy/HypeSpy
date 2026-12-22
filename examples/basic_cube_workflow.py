from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import hyperspectralspy as hs

cube = hs.load(Path(__file__).resolve().parents[1] / "tests" / "data" / "cube1.hdr")

print("=" * 60)
print("Cube Summary")
print("=" * 60)
print(cube)

print("\nBasic Properties")
print("----------------")
print("Shape:", cube.shape)
print("Lines:", cube.lines)
print("Samples:", cube.samples)
print("Bands:", cube.bands)
print("Data Type:", cube.dtype)
print("Memory:", cube.memory_usage_str)
print("Spectral Range:", cube.spectral_range)
print("Spectral Resolution:", cube.spectral_resolution)

print("\nBand")
print("----")
band = cube.band(50)
print("Band shape:", band.shape)

print("\nSpectrum")
print("--------")
spec = cube.spectrum(100, 100)
print("Spectrum shape:", spec.shape)

print("\nPixel")
print("-----")
pixel = cube.pixel(100, 100)
print("Pixel equals spectrum:", np.array_equal(spec, pixel))

print("\nStatistics")
print("----------")
print("Min :", cube.min())
print("Max :", cube.max())
print("Mean:", cube.mean())
print("Std :", cube.std())

print("\nCopy")
print("----")
cube2 = cube.copy()
print("Copy equal:", cube == cube2)

print("\nType Conversion")
print("----------------")
cube_float = cube.astype(np.float32)
print("Original:", cube.dtype)
print("Converted:", cube_float.dtype)

# cube = cube.numpy()
print("\nNumPy Compatibility")
print("-------------------")
print("np.mean(cube):", np.mean(cube))
print("np.max(cube):", np.max(cube))

print("\nIndexing")
print("--------")
print("Spectrum:", cube[100, 100].shape)
print("Band:", cube[:, :, 20].shape)

crop = cube[:, :, 20:50]
print("Crop:", crop.shape)
print("Crop Bands:", crop.bands)

crop2 = cube[100:300, 200:500, :]
print("Spatial Crop:", crop2.shape)

print(cube.plot)

cube.plot.band(50)

cube.plot.band(
    100,
    cmap="viridis",
)

cube.plot.band(
    150,
    cmap="inferno",
    colorbar=False,
)


fig, ax = plt.subplots(figsize=(8, 5))

cube.plot.spectrum(200, 300, ax=ax, label="Point A")
cube.plot.spectrum(350, 600, ax=ax, label="Point B")
cube.plot.spectrum(500, 700, ax=ax, label="Point C")

plt.show()

cube.plot.rgb(stretch=True, percentiles=(2, 98))

print("-" * 40)
print("Statistics")
print("-" * 40)

print("Mean       :", cube.analysis.mean())
print("Std        :", cube.analysis.std())
print("Min        :", cube.analysis.min())
print("Max        :", cube.analysis.max())
print("Median     :", cube.analysis.median())
print("P5         :", cube.analysis.percentile(5))
print("P95        :", cube.analysis.percentile(95))

print()

print("Verification")

assert np.isclose(cube.analysis.mean(), np.mean(cube.data))
assert np.isclose(cube.analysis.std(), np.std(cube.data))
assert np.isclose(cube.analysis.min(), np.min(cube.data))
assert np.isclose(cube.analysis.max(), np.max(cube.data))
assert np.isclose(cube.analysis.median(), np.median(cube.data))
assert np.isclose(
    cube.analysis.percentile(95),
    np.percentile(cube.data, 95),
)

print("✓ All statistical tests passed.")

print("\nEverything works! 🎉")
