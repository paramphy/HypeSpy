"""
ENVI hyperspectral data reader.

This module provides the ENVIReader class for reading hyperspectral
datasets stored in ENVI format.

Supported binary formats
------------------------
- BIL (Band Interleaved by Line)
- BSQ (Band Sequential)
- BIP (Band Interleaved by Pixel)
"""

from pathlib import Path

import numpy as np

from hyperspectralspy.core import HyperspectralCube

from .base import BaseReader
from .exceptions import InvalidHeaderError, MissingFileError
from .models import ENVIHeader
from .constants import ENVI_DTYPE_MAP, SUPPORTED_INTERLEAVES
from .exceptions import (
    FileFormatError,
    InvalidHeaderError,
    MissingFileError,
    UnsupportedDataTypeError,
    UnsupportedInterleaveError,
)


class ENVIReader(BaseReader):
    """
    Reader for ENVI hyperspectral datasets.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to either the ENVI header (.hdr) file or one of the
        associated binary files (.bil, .bsq or .bip).

    Notes
    -----
    The reader automatically locates the corresponding header and
    binary files before loading the dataset.

    Examples
    --------
    >>> reader = ENVIReader("sample.hdr")
    >>> cube = reader.read()

    >>> reader = ENVIReader("sample.bil")
    >>> cube = reader.read()
    """

    def __init__(self, filename: str | Path) -> None:
        """
        Initialize the ENVI reader.

        Parameters
        ----------
        filename : str or pathlib.Path
            Path to the ENVI dataset.
        """
        super().__init__(filename)

        self.header_file: Path
        self.binary_file: Path
        self.dataset_name: str

        self._find_files()

    def read(self) -> HyperspectralCube:
        """
        Read an ENVI hyperspectral dataset.

        Returns
        -------
        HyperspectralCube
            Loaded hyperspectral cube.

        Notes
        -----
        The loading process consists of four steps:

        1. Read and parse the ENVI header.
        2. Validate the parsed header.
        3. Read the binary hyperspectral data.
        4. Construct a HyperspectralCube.
        """
        # Read the ENVI header
        header = self._read_header()

        # Validate header contents
        self._validate_header(header)

        # Read binary image cube
        data = self._read_binary(header)

        # Build metadata dictionary
        metadata = dict(header.attributes)

        metadata.update(
            {
                "interleave": header.interleave,
                "byte_order": header.byte_order,
                "header_offset": header.header_offset,
                "data_type": header.data_type,
                "lines": header.lines,
                "samples": header.samples,
                "bands": header.bands,
            }
        )

        return HyperspectralCube(
        data=data,
        wavelengths=header.wavelengths,
        metadata=metadata,
        )

    def _find_files(self) -> None:
        """
        Locate the ENVI header and binary files.

        Raises
        ------
        MissingFileError
            If the required header or binary file cannot be found.
        """
        suffix = self.filename.suffix.lower()

        # ---------------------------------------------------------
        # User supplied the header file
        # ---------------------------------------------------------

        if suffix == ".hdr":

            self.header_file = self.filename

            for extension in (".bil", ".bsq", ".bip"):
                candidate = self.filename.with_suffix(extension)

                if candidate.exists():
                    self.binary_file = candidate
                    break

            else:
                raise MissingFileError(
                    f"No ENVI binary file found for "
                    f"'{self.header_file.name}'."
                )

        # ---------------------------------------------------------
        # User supplied the binary file
        # ---------------------------------------------------------

        elif suffix in (".bil", ".bsq", ".bip"):

            self.binary_file = self.filename
            self.header_file = self.filename.with_suffix(".hdr")

            if not self.header_file.exists():
                raise MissingFileError(
                    f"Header file '{self.header_file.name}' "
                    "was not found."
                )

        # ---------------------------------------------------------
        # Unsupported extension
        # ---------------------------------------------------------

        else:
            raise MissingFileError(
                "Unsupported file extension. "
                "Expected one of "
                "'.hdr', '.bil', '.bsq' or '.bip'."
            )

        # ---------------------------------------------------------
        # Final verification
        # ---------------------------------------------------------

        if not self.binary_file.exists():
            raise MissingFileError(
                f"Binary file '{self.binary_file.name}' "
                "was not found."
            )

        self.dataset_name = self.header_file.stem

    def _read_header(self) -> ENVIHeader:
        """
        Read and parse an ENVI header.

        Returns
        -------
        ENVIHeader
            Parsed ENVI header information.
        """
        text = self.header_file.read_text(encoding="utf-8")

        metadata = self._parse_header(text)

        try:
            wavelengths = self._parse_wavelengths(
                metadata.pop("wavelength")
            )

            header = ENVIHeader(
                lines=int(metadata.pop("lines")),
                samples=int(metadata.pop("samples")),
                bands=int(metadata.pop("bands")),
                interleave=metadata.pop("interleave").lower(),
                data_type=int(metadata.pop("data type")),
                byte_order=int(metadata.pop("byte order", 0)),
                header_offset=int(metadata.pop("header offset", 0)),
                wavelengths=wavelengths,
                attributes=metadata,
            )

        except KeyError as exc:
            raise InvalidHeaderError(
                f"Missing required ENVI header field: {exc.args[0]}"
            ) from exc

        except ValueError as exc:
            raise InvalidHeaderError(str(exc)) from exc

        return header
    
    def _parse_header(self, text: str) -> dict[str, str]:
        """
        Parse an ENVI header into a dictionary.

        Parameters
        ----------
        text
            Header file contents.

        Returns
        -------
        dict
            Parsed key-value pairs.
        """
        metadata: dict[str, str] = {}

        lines = iter(text.splitlines())

        for line in lines:

            line = line.strip()

            if (
                not line
                or line.startswith(";")
                or "=" not in line
            ):
                continue

            key, value = line.split("=", 1)

            key = key.strip().lower()
            value = value.strip()

            if value.startswith("{"):

                while not value.endswith("}"):

                    try:
                        value += "\n" + next(lines).strip()

                    except StopIteration as exc:
                        raise InvalidHeaderError(
                            "Unterminated brace-delimited value."
                        ) from exc

                value = value[1:-1].strip()

            metadata[key] = value

        return metadata
    
    def _parse_wavelengths(
    self,
    value: str,
    ) -> np.ndarray:
        """
        Parse wavelength values from an ENVI header.

        Parameters
        ----------
        value
            Text inside the wavelength field.

        Returns
        -------
        numpy.ndarray
            Wavelength values.
        """
        try:
            wavelengths = [
                float(item.strip())
                for item in value.split(",")
                if item.strip()
            ]

        except ValueError as exc:
            raise InvalidHeaderError(
                "Unable to parse wavelength values."
            ) from exc

        return np.asarray(
            wavelengths,
            dtype=np.float64,
        )
    
    def _validate_header(self, header: ENVIHeader) -> None:
        """
        Validate an ENVI header.

        Parameters
        ----------
        header
            Parsed ENVI header.

        Raises
        ------
        InvalidHeaderError
            If the header contains inconsistent information.

        UnsupportedDataTypeError
            If the ENVI data type is not supported.

        UnsupportedInterleaveError
            If the interleave format is not supported.
        """
        if header.lines <= 0:
            raise InvalidHeaderError(
                "'lines' must be greater than zero."
            )

        if header.samples <= 0:
            raise InvalidHeaderError(
                "'samples' must be greater than zero."
            )

        if header.bands <= 0:
            raise InvalidHeaderError(
                "'bands' must be greater than zero."
            )

        if header.interleave not in SUPPORTED_INTERLEAVES:
            raise UnsupportedInterleaveError(
                f"Unsupported interleave '{header.interleave}'."
            )

        if header.data_type not in ENVI_DTYPE_MAP:
            raise UnsupportedDataTypeError(
                f"Unsupported ENVI data type {header.data_type}."
            )

        if len(header.wavelengths) != header.bands:
            raise InvalidHeaderError(
                "Number of wavelengths does not match "
                "the number of spectral bands."
            )
        
    def _read_binary(self, header: ENVIHeader) -> np.ndarray:
        """
        Read the ENVI binary file.

        Parameters
        ----------
        header
            Parsed ENVI header.

        Returns
        -------
        numpy.ndarray
            Hyperspectral cube with shape
            (lines, samples, bands).

        Raises
        ------
        FileFormatError
            If the binary data is inconsistent with the header.
        """
        dtype = np.dtype(
            ENVI_DTYPE_MAP[header.data_type]
        )

        if header.byte_order == 1:
            dtype = dtype.newbyteorder(">")
        else:
            dtype = dtype.newbyteorder("<")

        data = np.fromfile(
            self.binary_file,
            dtype=dtype,
            offset=header.header_offset,
        )

        expected_size = (
            header.lines
            * header.samples
            * header.bands
        )

        if data.size != expected_size:
            raise FileFormatError(
                "Binary file size does not match "
                "the dimensions specified in the ENVI header."
            )

        if header.interleave == "bil":

            data = data.reshape(
                header.lines,
                header.bands,
                header.samples,
            )

            data = np.transpose(
                data,
                (0, 2, 1),
            )

        elif header.interleave == "bsq":

            data = data.reshape(
                header.bands,
                header.lines,
                header.samples,
            )

            data = np.transpose(
                data,
                (1, 2, 0),
            )

        elif header.interleave == "bip":

            data = data.reshape(
                header.lines,
                header.samples,
                header.bands,
            )

        return data
    
    @property
    def shape(self) -> tuple[int, int, int]:
        """
        Shape of the dataset stored on disk.

        Returns
        -------
        tuple
            (lines, samples, bands)

        Notes
        -----
        This property reads only the header information and does not
        load the binary data.
        """
        header = self._read_header()
        return header.shape
    
    @property
    def wavelengths(self) -> np.ndarray:
        """
        Return wavelength values without loading the cube.
        """
        return self._read_header().wavelengths