"""
Reader registry for HyperspectralSpy.

This module maintains the mapping between supported file
extensions and their corresponding reader classes.

The registry allows the high-level loading interface to
automatically select the appropriate reader without knowing
implementation details.
"""

from __future__ import annotations

from pathlib import Path
from typing import Type

from .base import BaseReader
from .envi import ENVIReader


class ReaderRegistry:
    """
    Registry of hyperspectral dataset readers.

    Readers are associated with one or more file extensions.

    Examples
    --------
    >>> registry = ReaderRegistry()

    >>> reader = registry.get_reader(".bil")

    >>> cube = reader("sample.bil").read()
    """

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._readers: dict[str, Type[BaseReader]] = {}

    def register(
        self,
        extensions: str | list[str] | tuple[str, ...],
        reader: Type[BaseReader],
    ) -> None:
        """
        Register a reader for one or more file extensions.

        Parameters
        ----------
        extensions
            File extension or sequence of extensions.

        reader
            Reader class.
        """
        if isinstance(extensions, str):
            extensions = [extensions]

        for extension in extensions:
            self._readers[extension.lower()] = reader

    def get_reader(
        self,
        filename: str | Path,
    ) -> Type[BaseReader]:
        """
        Return the appropriate reader for a dataset.

        Parameters
        ----------
        filename
            Dataset filename.

        Returns
        -------
        BaseReader
            Reader class associated with the file extension.

        Raises
        ------
        ValueError
            If no reader is registered for the supplied file
            extension.
        """
        suffix = Path(filename).suffix.lower()

        try:
            return self._readers[suffix]

        except KeyError as exc:
            raise ValueError(
                f"No reader is registered for '{suffix}'."
            ) from exc

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """
        Return all supported file extensions.

        Returns
        -------
        tuple of str
            Registered file extensions.
        """
        return tuple(sorted(self._readers.keys()))

    def __contains__(self, extension: str) -> bool:
        """
        Return True if an extension is registered.
        """
        return extension.lower() in self._readers

    def __len__(self) -> int:
        """
        Return the number of registered extensions.
        """
        return len(self._readers)


#
# Global registry used throughout the package
#

registry = ReaderRegistry()

#
# Register built-in readers
#

registry.register(
    (
        ".hdr",
        ".bil",
        ".bsq",
        ".bip",
    ),
    ENVIReader,
)