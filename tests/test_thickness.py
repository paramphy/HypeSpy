from types import SimpleNamespace

import numpy as np

from hyperspectralspy.analysis.thickness import (
    detect_reflectance_fringes,
    estimate_thickness_from_envelope,
    estimate_thickness_map,
)


def _synthetic_reflectance(wavelengths_nm, *, thickness_nm=1400.0, index=2.2):
    phase = 4 * np.pi * index * thickness_nm / wavelengths_nm + 0.31
    return 0.55 + 0.22 * np.cos(phase)


def test_spectrum_estimator_recovers_synthetic_thickness_for_all_indices():
    wavelengths = np.linspace(450, 900, 451)
    reflectance = _synthetic_reflectance(wavelengths)
    result = estimate_thickness_from_envelope(
        wavelengths, reflectance,
        refractive_indices=(1.5, 2.0, 2.5, 3.0),
        smoothing_window=7, prominence=0.04,
    )

    assert result.valid
    assert result.maxima_count >= 4
    assert result.minima_count >= 4
    assert result.confidence == "high"
    np.testing.assert_allclose(result.optical_thickness_nm, 2.2 * 1400, rtol=0.02)
    for index in (1.5, 2.0, 2.5, 3.0):
        np.testing.assert_allclose(
            result.thickness_nm_by_index[index], result.optical_thickness_nm / index
        )


def test_fringe_detection_handles_nan_segments_without_envelope_bridge():
    wavelengths = np.linspace(450, 900, 451)
    reflectance = _synthetic_reflectance(wavelengths)
    reflectance[180:210] = np.nan
    detected = detect_reflectance_fringes(
        wavelengths, reflectance, smoothing_window=7, prominence=0.04
    )

    assert detected.maxima_indices.size >= 2
    assert detected.minima_indices.size >= 2
    assert np.isnan(detected.upper_envelope[180:210]).all()
    assert np.isnan(detected.lower_envelope[180:210]).all()


def test_insufficient_fringes_are_invalid_without_extrapolation():
    wavelengths = np.linspace(450, 900, 451)
    reflectance = np.full_like(wavelengths, 0.5)
    result = estimate_thickness_from_envelope(wavelengths, reflectance)
    assert not result.valid
    assert result.confidence_code == 0
    assert np.isnan(result.optical_thickness_nm)


def test_map_uses_same_fringe_detection_for_each_index_and_respects_mask():
    wavelengths = np.linspace(450, 900, 451)
    spectrum = _synthetic_reflectance(wavelengths)
    cube = SimpleNamespace(
        data=np.stack((spectrum, np.full_like(spectrum, 0.5))).reshape(1, 2, -1),
        wavelengths=wavelengths,
    )
    result = estimate_thickness_map(
        cube, mask=np.array([[True, False]]), prominence=0.04,
        smoothing_window=7,
    )

    assert result.valid_mask.tolist() == [[True, False]]
    assert np.isfinite(result.thickness_maps_nm[2.0][0, 0])
    assert np.isnan(result.thickness_maps_nm[2.0][0, 1])
    np.testing.assert_allclose(
        result.thickness_maps_nm[1.5][0, 0] / result.thickness_maps_nm[3.0][0, 0], 2
    )
