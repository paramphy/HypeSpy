"""
Base classes for hyperspectral file readers.

This module defines the abstract interface that all file readers
must implement.

Every reader in HyperspectralSpy should inherit from BaseReader
and implement the ``read()`` method.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseReader(ABC):
    """
    Abstract base class for hyperspectral dataset readers.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the hyperspectral dataset.

    Notes
    -----
    Every subclass must implement the :meth:`read` method.

    Examples
    --------
    >>> reader = ENVIReader("sample.bil")
    >>> cube = reader.read()
    """

    def __init__(self, filename: str | Path) -> None:
        """
        Initialize the reader.

        Parameters
        ----------
        filename : str or pathlib.Path
            Path to the dataset.
        """
        self.filename = Path(filename)

    @abstractmethod
    def read(self) -> Any:
        """
        Read the dataset.

        Returns
        -------
        Any
            The object produced by the reader.

        Notes
        -----
        For most readers this will eventually be a
        ``HyperspectralCube`` instance.
        """
        raise NotImplementedError(
            "Subclasses must implement the 'read()' method."
        )