"""
Data models used by the HyperspectralSpy IO package.

This module defines structured representations of metadata
read from supported hyperspectral file formats.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class ENVIHeader:
    """
    Representation of an ENVI header.

    Parameters
    ----------
    lines
        Number of image lines (spatial Y).

    samples
        Number of image samples (spatial X).

    bands
        Number of spectral bands.

    interleave
        Storage order of the hyperspectral cube.

        Supported values are

        - "bil"
        - "bsq"
        - "bip"

    data_type
        ENVI data type identifier.

    wavelengths
        Wavelength values in nanometers.

    byte_order
        Byte order of the binary file.

    header_offset
        Number of bytes before image data begins.

    attributes
        Dictionary containing additional ENVI header fields
        that are not explicitly represented by this class.
    """

    lines: int

    samples: int

    bands: int

    interleave: str

    data_type: int

    wavelengths: np.ndarray

    byte_order: int = 0

    header_offset: int = 0

    attributes: dict[str, str] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        """
        Shape of the hyperspectral cube.

        Returns
        -------
        tuple
            (lines, samples, bands)
        """
        return (
            self.lines,
            self.samples,
            self.bands,
        )

    @property
    def dtype(self):
        """
        Return the ENVI data type identifier.

        Notes
        -----
        This property returns the ENVI datatype number.

        Conversion to a NumPy dtype is handled by the IO module.
        """
        return self.data_type

    def __repr__(self) -> str:
        """
        Return a concise representation of the header.
        """
        return (
            f"ENVIHeader("
            f"shape={self.shape}, "
            f"interleave='{self.interleave}', "
            f"data_type={self.data_type})"
        )
