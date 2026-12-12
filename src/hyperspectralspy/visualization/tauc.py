"""Tauc fit diagnostic plots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from hyperspectralspy.analysis.bandgap import tauc_transform


def plot_tauc_fit(energy_eV, quantity, transition, fit_result, *, label="ROI",
                  figsize=(9, 8)):
    energy = np.asarray(energy_eV, dtype=float)
    ordinate = tauc_transform(energy, quantity, transition)
    fig, (ax, residual_ax, slope_ax) = plt.subplots(
        3, 1, figsize=figsize, sharex=False,
        gridspec_kw={"height_ratios": [3, 1, 1]},
    )
    ax.plot(energy, ordinate, color="black", lw=1.4, label="Tauc data")
    for key, fit_range_key, color, name in (
        ("initial_fit", "initial_range_eV", "tab:orange", "Initial"),
        ("best_fit", "best_range_eV", "red", "Refined"),
    ):
        stats = fit_result[key]
        lo, hi = fit_result[fit_range_key]
        valid = (np.isfinite(ordinate) & (energy >= lo) & (energy <= hi))
        if valid.sum() >= 2 and np.isfinite(stats["slope"]):
            x = energy[valid]
            predicted = stats["slope"]*x + stats["intercept"]
            ax.plot(x, predicted, "--", color=color, lw=2,
                    label=f"{name}: R²={stats['r_squared']:.4f}")
            if name == "Refined":
                residual_ax.plot(x, ordinate[valid]-predicted, "o-", ms=3,
                                 color=color, label="Refined residuals")
            eg = stats["bandgap_eV"]
            if np.isfinite(eg):
                ax.axvline(eg, color=color, ls=":", alpha=.8,
                           label=f"{name} Eg={eg:.3f} eV")
    edge = fit_result.get("detected_edge_eV", np.nan)
    if np.isfinite(edge):
        ax.axvline(edge, color="tab:green", ls="-.", alpha=.8,
                   label=f"Detected edge={edge:.3f} eV")
    span = fit_result.get("local_bandgap_span_eV", np.nan)
    ax.set(title=f"{label}: fixed-width Tauc fit; local Eg span={span:.3g} eV",
           ylabel=f"{transition.replace('_', ' ')} Tauc ordinate")
    residual_ax.axhline(0, color="black", lw=1)
    residual_ax.set(xlabel="Photon energy (eV)", ylabel="Residual")
    sensitivity = fit_result.get("slope_sensitivity", [])
    if sensitivity:
        variations = [100*row["slope_variation_fraction"] for row in sensitivity]
        delta_r2 = [row["delta_r_squared"] for row in sensitivity]
        slope_ax.plot(variations, delta_r2, "o-", ms=3, color="tab:purple")
        slope_ax.axhline(0, color="black", lw=1)
    slope_ax.set(xlabel="Slope perturbation (%)", ylabel="ΔR²",
                 title="Post-midpoint slope sensitivity (intercept held fixed)")
    ax.grid(alpha=.25); residual_ax.grid(alpha=.25); slope_ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, (ax, residual_ax)
