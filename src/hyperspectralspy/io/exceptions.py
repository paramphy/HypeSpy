"""
Custom exceptions for the HyperspectralSpy IO package.

Using dedicated exceptions makes it easier for users to identify
and handle specific errors when reading hyperspectral datasets.
"""


class HyperspectralSpyIOError(Exception):
    """
    Base exception for all IO-related errors.

    All exceptions raised by the IO package should inherit from
    this class.
    """

    pass


class MissingFileError(HyperspectralSpyIOError):
    """
    Raised when a required file cannot be found.

    Examples
    --------
    - Missing .hdr file
    - Missing .bil file
    - Invalid file path
    """

    pass


class InvalidHeaderError(HyperspectralSpyIOError):
    """
    Raised when an ENVI header is malformed or missing
    required information.

    Examples
    --------
    - Missing 'bands'
    - Missing 'samples'
    - Invalid wavelength list
    - Corrupted header syntax
    """

    pass


class UnsupportedDataTypeError(HyperspectralSpyIOError):
    """
    Raised when an ENVI data type is not supported by
    HyperspectralSpy.
    """

    pass


class UnsupportedInterleaveError(HyperspectralSpyIOError):
    """
    Raised when an unsupported ENVI interleave format
    is encountered.
    """

    pass


class FileFormatError(HyperspectralSpyIOError):
    """
    Raised when the binary hyperspectral data is inconsistent
    with the information stored in the header.

    Examples
    --------
    - Incorrect file size
    - Corrupted binary data
    - Invalid reshape operation
    """

    pass
