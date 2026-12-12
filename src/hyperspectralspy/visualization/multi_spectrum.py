"""Plot multiple spectra on a shared wavelength axis."""

from __future__ import annotations

import matplotlib.pyplot as plt


def plot_spectra(wavelengths, spectra, labels, *, title="Spectra",
                 ylabel="Reflectance", figsize=(10, 6), ax=None):
    if len(spectra) != len(labels):
        raise ValueError("spectra and labels must have the same length.")
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    for spectrum, label in zip(spectra, labels):
        ax.plot(wavelengths, spectrum, lw=1.3, label=str(label))
    ax.set(title=title, xlabel="Wavelength (nm)", ylabel=ylabel)
    ax.grid(alpha=0.25)
    if labels:
        ax.legend(fontsize=8, ncol=2)
    if created:
        fig.tight_layout()
    return fig, ax
