import numpy as np

from hyperspectralspy.analysis.bandgap import (
    bandgap_from_cube,
    edge_centered_fit_range,
    optimize_tauc_map,
    optimize_tauc_spectrum,
    tauc_transform,
)
from hyperspectralspy.core.cube import HyperspectralCube


def test_direct_tauc_transform():
    energy = np.array([1.0, 2.0, 3.0])
    q = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(tauc_transform(energy, q, "direct_allowed"), [1, 16, 81])


def test_pixelwise_midpoint_optimizer_recovers_synthetic_gap():
    energy = np.linspace(1.5, 3.5, 101)
    gaps = np.array([[1.80, 1.83], [1.85, 1.88]])
    quantity = np.maximum(energy[None, None, :] - gaps[..., None], 0) ** 0.5
    quantity /= energy[None, None, :]
    result = optimize_tauc_map(
        quantity, energy, fit_range_eV=(2.0, 3.0),
        max_midpoint_shift_eV=0.20, midpoint_step_eV=0.05,
        min_step_eV=0.0125, min_points=6, minimum_r_squared=0.9,
    )
    assert result["accepted_mask"].all()
    np.testing.assert_allclose(result["bandgap_eV"], gaps, atol=1e-6)


def test_cube_analysis_bandgap_interface():
    energy = np.linspace(1.5, 3.5, 101)
    reflectance = np.broadcast_to(
        np.exp(-np.maximum(energy - 1.8, 0)), (2, 3, energy.size)
    ).copy()
    cube = HyperspectralCube(data=reflectance, wavelengths=1239.841984 / energy)
    result = cube.analysis.bandgap(
        method="reflection", fit_range_eV=(2.0, 3.0),
        minimum_r_squared=0.5,
    )
    assert result.bandgap_eV.shape == (2, 3)
    assert result.method == "reflection"


def test_manual_and_edge_centered_fit_ranges_are_available():
    energy = np.linspace(1.5, 3.5, 101)
    gap = 2.0
    quantity = np.sqrt(np.maximum(energy-gap, 0)) / energy
    manual = (2.1, 2.7)

    manual_result = optimize_tauc_spectrum(
        energy, quantity, initial_fit_range_eV=manual,
        edge_search_range_eV=(1.8, 2.5), minimum_points=6,
    )
    automatic_result = optimize_tauc_spectrum(
        energy, quantity, initial_fit_range_eV=None,
        edge_window_fraction=0.30,
        edge_search_range_eV=(1.8, 2.5), minimum_points=6,
    )

    assert manual_result["initial_range_eV"] == manual
    edge = automatic_result["detected_edge_eV"]
    np.testing.assert_allclose(
        automatic_result["initial_range_eV"], edge_centered_fit_range(edge, 0.30)
    )


def test_bandgap_cube_manual_and_automatic_ranges():
    energy = np.linspace(1.5, 3.5, 101)
    gap = 2.0
    quantity = np.sqrt(np.maximum(energy-gap, 0)) / energy
    reflectance = np.broadcast_to(10**(-quantity), (2, 2, energy.size)).copy()
    cube = HyperspectralCube(data=reflectance, wavelengths=1239.841984 / energy)

    manual = (2.1, 2.7)
    manual_result = bandgap_from_cube(
        cube, method="reflection", fit_range_eV=manual,
        minimum_r_squared=0.0,
    )
    automatic_result = bandgap_from_cube(
        cube, method="reflection", fit_range_eV=None,
        edge_window_fraction=0.30, edge_search_range_eV=(1.8, 2.5),
        minimum_r_squared=0.0,
    )

    assert manual_result.metadata["fit_range_eV"] == manual
    assert manual_result.metadata["detected_edge_eV"] is None
    auto_edge = automatic_result.metadata["detected_edge_eV"]
    np.testing.assert_allclose(
        automatic_result.metadata["fit_range_eV"], edge_centered_fit_range(auto_edge, 0.30)
    )
