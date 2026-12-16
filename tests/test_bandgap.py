import numpy as np
import hyperspectralspy.analysis.bandgap as bandgap_module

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


def test_roi_refinement_runs_when_initial_step_is_below_minimum_step():
    energy = np.linspace(1.5, 3.5, 101)
    gap = 1.8
    quantity = np.sqrt(np.maximum(energy-gap, 0)) / energy
    result = optimize_tauc_spectrum(
        energy, quantity, initial_fit_range_eV=(2.0, 3.0),
        maximum_midpoint_shift_eV=0.05, midpoint_step_eV=0.01,
        minimum_step_eV=0.0125, minimum_points=6,
        bandgap_bounds_eV=(0.5, 3.5), minimum_r_squared=0.0,
    )

    assert len(result["candidates"]) >= 3
    assert result["stability_verified"]
    assert np.isfinite(result["local_bandgap_span_eV"])


def test_roi_stability_span_is_reported_outside_plausibility_bounds():
    energy = np.linspace(1.5, 3.5, 101)
    gap = 1.8
    quantity = np.sqrt(np.maximum(energy-gap, 0)) / energy
    result = optimize_tauc_spectrum(
        energy, quantity, initial_fit_range_eV=(2.0, 3.0),
        maximum_midpoint_shift_eV=0.05, midpoint_step_eV=0.01,
        minimum_step_eV=0.0125, minimum_points=6,
        bandgap_bounds_eV=(2.0, 3.5), minimum_r_squared=0.0,
    )

    assert not result["best_fit_accepted"]
    assert result["stability_verified"]
    assert np.isfinite(result["local_bandgap_span_eV"])


def test_roi_and_pixel_map_use_matching_midpoint_fit_rules():
    energy = np.linspace(1.5, 3.5, 101)
    gap = 1.8
    quantity = np.sqrt(np.maximum(energy-gap, 0)) / energy
    fit_options = {
        "maximum_midpoint_shift_eV": 0.05,
        "midpoint_step_eV": 0.01,
        "minimum_step_eV": 0.0125,
        "minimum_points": 6,
        "bandgap_bounds_eV": (0.5, 3.5),
        "minimum_r_squared": 0.0,
    }
    roi = optimize_tauc_spectrum(
        energy, quantity, initial_fit_range_eV=(2.0, 3.0), **fit_options,
    )
    progress = []
    pixel_map = optimize_tauc_map(
        quantity[None, None, :], energy, fit_range_eV=(2.0, 3.0),
        max_midpoint_shift_eV=fit_options["maximum_midpoint_shift_eV"],
        midpoint_step_eV=fit_options["midpoint_step_eV"],
        min_step_eV=fit_options["minimum_step_eV"],
        min_points=fit_options["minimum_points"],
        bandgap_bounds_eV=fit_options["bandgap_bounds_eV"],
        minimum_r_squared=fit_options["minimum_r_squared"],
        progress_callback=progress.append,
    )

    roi_midpoint = sum(roi["best_range_eV"]) / 2
    np.testing.assert_allclose(pixel_map["midpoint_eV"], [[roi_midpoint]], atol=1e-8)
    np.testing.assert_allclose(
        pixel_map["bandgap_eV"], [[roi["best_fit"]["bandgap_eV"]]], atol=1e-8
    )
    np.testing.assert_allclose(
        pixel_map["r_squared"], [[roi["best_fit"]["r_squared"]]], atol=1e-10
    )
    assert progress[0]["stage"] == "initial_fit"
    assert any(item["stage"] == "midpoint_refinement" for item in progress)


def test_roi_midpoint_refines_across_multiple_step_sizes(monkeypatch):
    energy = np.linspace(1.0, 3.0, 101)
    quantity = np.ones_like(energy)

    def controlled_fit(_energy, _quantity, _transition, fit_range, _min_points, _bounds):
        midpoint = sum(fit_range) / 2
        r_squared = 0.95-(midpoint-2.03)**2
        return {
            "fit_min_eV": fit_range[0], "fit_max_eV": fit_range[1],
            "n_points": 20, "slope": 1.0, "intercept": -2.0,
            "r_squared": r_squared, "rmse": 1-r_squared,
            "bandgap_eV": 2.0, "adjusted_r_squared": r_squared,
            "huber_rmse": 1-r_squared, "residual_trend": 0.0,
            "accepted": True, "search_eligible": True, "physical_fit": True,
        }

    monkeypatch.setattr(bandgap_module, "_tauc_spectrum_fit", controlled_fit)
    result = optimize_tauc_spectrum(
        energy, quantity, initial_fit_range_eV=(1.5, 2.5),
        maximum_midpoint_shift_eV=0.05, midpoint_step_eV=0.01,
        minimum_step_eV=0.00125, minimum_points=6,
    )

    assert result["midpoint_iterations"] > 1
    np.testing.assert_allclose(sum(result["best_range_eV"])/2, 2.03, atol=1e-8)


def test_negative_tauc_slopes_and_bandgaps_are_not_reported_as_fits():
    energy = np.linspace(1.5, 3.5, 101)
    for ordinate in (3.5-energy, energy+1.0):
        quantity = np.sqrt(ordinate) / energy
        roi = optimize_tauc_spectrum(
            energy, quantity, initial_fit_range_eV=(1.8, 3.2),
            maximum_midpoint_shift_eV=0.0, midpoint_step_eV=0.01,
            minimum_step_eV=0.00125, minimum_points=6,
        )
        pixel = optimize_tauc_map(
            quantity[None, None, :], energy, fit_range_eV=(1.8, 3.2),
            max_midpoint_shift_eV=0.0, midpoint_step_eV=0.01,
            min_step_eV=0.00125, min_points=6,
        )

        assert np.isnan(roi["best_fit"]["slope"])
        assert np.isnan(roi["best_fit"]["bandgap_eV"])
        assert all(np.isnan(row["slope"]) and np.isnan(row["bandgap_eV"])
                   for row in roi["candidates"])
        assert np.isnan(pixel["slope"][0, 0])
        assert np.isnan(pixel["bandgap_eV"][0, 0])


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


def test_roi_optimizer_moves_from_nan_bandgap_to_finite_candidate(monkeypatch):
    energy = np.linspace(1.0, 3.0, 101)
    quantity = np.ones_like(energy)

    def controlled_fit(_energy, _quantity, _transition, fit_range, _min_points, _bounds):
        midpoint = sum(fit_range) / 2
        if abs(midpoint-2.10) < 1e-8:
            eg = 1.8
            r_squared = 0.70
        else:
            eg, r_squared = np.nan, 0.60
        return {
            "fit_min_eV": fit_range[0], "fit_max_eV": fit_range[1],
            "n_points": 20, "slope": 1.0, "intercept": -eg,
            "r_squared": r_squared, "rmse": 0.1, "bandgap_eV": eg,
            "adjusted_r_squared": r_squared, "huber_rmse": 0.1,
            "residual_trend": 0.0, "accepted": np.isfinite(eg),
            "search_eligible": True, "physical_fit": np.isfinite(eg) and eg > 0,
        }

    monkeypatch.setattr(bandgap_module, "_tauc_spectrum_fit", controlled_fit)
    result = optimize_tauc_spectrum(
        energy, quantity, initial_fit_range_eV=(1.5, 2.5),
        midpoint_step_eV=0.05, minimum_step_eV=0.0125,
        minimum_points=6, edge_search_range_eV=(1.2, 2.8),
    )

    assert np.isnan(result["initial_fit"]["bandgap_eV"])
    assert np.isfinite(result["best_fit"]["bandgap_eV"])
    np.testing.assert_allclose(result["best_range_eV"], (1.6, 2.6))


def test_pixel_optimizer_moves_from_nan_bandgap_to_finite_candidate(monkeypatch):
    energy = np.linspace(1.0, 3.0, 101)
    quantity = np.ones((1, 1, energy.size))

    def controlled_group(_y, x, _min_points):
        midpoint = float(np.mean(x))
        if abs(midpoint-2.10) < 1e-8:
            eg = 1.8
            r_squared = 0.70
        else:
            eg, r_squared = np.nan, 0.60
        size = 1
        return (np.full(size, 1.0), np.full(size, -eg),
                np.full(size, r_squared), np.full(size, 0.1),
                np.full(size, eg), np.full(size, len(x), dtype=np.int32))

    monkeypatch.setattr(bandgap_module, "_fit_group", controlled_group)
    result = optimize_tauc_map(
        quantity, energy, fit_range_eV=(1.5, 2.5),
        max_midpoint_shift_eV=0.20, midpoint_step_eV=0.05,
        min_step_eV=0.0125, min_points=6,
        bandgap_bounds_eV=(0.5, 3.5), minimum_r_squared=0.5,
    )

    np.testing.assert_allclose(result["midpoint_eV"], [[2.10]], atol=1e-8)
    np.testing.assert_allclose(result["bandgap_eV"], [[1.8]])
    assert result["accepted_mask"].all()
