"""
Custom exceptions for the HypeSpy IO package.

Using dedicated exceptions makes it easier for users to identify
and handle specific errors when reading hyperspectral datasets.
"""


class HypeSpyIOError(Exception):
    """
    Base exception for all IO-related errors.

    All exceptions raised by the IO package should inherit from
    this class.
    """

    pass


class MissingFileError(HypeSpyIOError):
    """
    Raised when a required file cannot be found.

    Examples
    --------
    - Missing .hdr file
    - Missing .bil file
    - Invalid file path
    """

    pass


class InvalidHeaderError(HypeSpyIOError):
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


class UnsupportedDataTypeError(HypeSpyIOError):
    """
    Raised when an ENVI data type is not supported by
    HypeSpy.
    """

    pass


class UnsupportedInterleaveError(HypeSpyIOError):
    """
    Raised when an unsupported ENVI interleave format
    is encountered.
    """

    pass


class FileFormatError(HypeSpyIOError):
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
