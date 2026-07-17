"""
Core hyperspectral cube object.

This module defines the HyperspectralCube class, which is the
central data structure used throughout HyperspectralSpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class HyperspectralCube:
    """
    Representation of a hyperspectral image cube.

    Parameters
    ----------
    data
        Three-dimensional hyperspectral data arranged as
        (lines, samples, bands).

    wavelengths
        Wavelength values corresponding to the spectral axis.

    metadata
        Optional metadata associated with the dataset.
    """

    data: np.ndarray

    wavelengths: np.ndarray

    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Validate the cube after initialization.
        """
        if self.data.ndim != 3:
            raise ValueError(
                "Hyperspectral data must be a 3D NumPy array "
                "(lines, samples, bands)."
            )

        if self.wavelengths.ndim != 1:
            raise ValueError(
                "Wavelengths must be a one-dimensional array."
            )

        if self.data.shape[2] != len(self.wavelengths):
            raise ValueError(
                "Number of wavelengths must equal the number "
                "of spectral bands."
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        """
        Shape of the hyperspectral cube.

        Returns
        -------
        tuple
            (lines, samples, bands)
        """
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        """
        NumPy data type of the cube.
        """
        return self.data.dtype

    @property
    def n_lines(self) -> int:
        """Number of image lines."""
        return self.shape[0]

    @property
    def n_samples(self) -> int:
        """Number of image samples."""
        return self.shape[1]

    @property
    def n_bands(self) -> int:
        """Number of spectral bands."""
        return self.shape[2]

    def band(self, index: int) -> np.ndarray:
        """
        Return a single spectral band.

        Parameters
        ----------
        index
            Band index.

        Returns
        -------
        numpy.ndarray
            Two-dimensional image.
        """
        return self.data[:, :, index]

    def spectrum(self, line: int, sample: int) -> np.ndarray:
        """
        Return the spectrum at a pixel.

        Parameters
        ----------
        line
            Image line.

        sample
            Image sample.

        Returns
        -------
        numpy.ndarray
            One-dimensional spectrum.
        """
        return self.data[line, sample, :]

    def mean_spectrum(self) -> np.ndarray:
        """
        Compute the mean spectrum of the entire cube.

        Returns
        -------
        numpy.ndarray
            Mean spectrum.
        """
        return self.data.mean(axis=(0, 1))

    def copy(self) -> "HyperspectralCube":
        """
        Return a deep copy of the cube.

        Returns
        -------
        HyperspectralCube
            Independent copy of the cube.
        """
        return HyperspectralCube(
            data=self.data.copy(),
            wavelengths=self.wavelengths.copy(),
            metadata=self.metadata.copy(),
        )

    def __repr__(self) -> str:
        """
        Return a concise string representation.
        """
        return (
            f"HyperspectralCube("
            f"shape={self.shape}, "
            f"dtype={self.dtype}, "
            f"bands={self.n_bands})"
        )