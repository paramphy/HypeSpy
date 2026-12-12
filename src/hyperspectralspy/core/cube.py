"""
Core hyperspectral data structure.

This module defines the HyperspectralCube class, which represents a
hyperspectral image cube together with its spectral calibration and
associated metadata.

The cube follows the convention:

    (lines, samples, bands)

and serves as the central object throughout HyperspectralSpy.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hyperspectralspy.analysis import CubeAnalyzer
from hyperspectralspy.preprocessing import CubeProcessor
from hyperspectralspy.visualization import CubePlotter
from hyperspectralspy.spatial.manager import SpatialAnalyzer

class HyperspectralCube:
    """
    A hyperspectral image cube.

    Parameters
    ----------
    data : numpy.ndarray
        Three-dimensional hyperspectral data with shape
        (lines, samples, bands).

    wavelengths : numpy.ndarray, optional
        Wavelength corresponding to each spectral band.

    metadata : dict, optional
        Dictionary containing additional metadata.

    name : str, optional
        Human-readable name of the dataset.
    """

    def __init__(
        self,
        data: np.ndarray,
        wavelengths: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        spectral_axis_name="Wavelength",
    ) -> None:

        self._validate_data(data)
        self._validate_wavelengths(data, wavelengths)
        self._validate_metadata(metadata)

        self._data = np.asarray(data)
        self._wavelengths = None if wavelengths is None else np.asarray(wavelengths, dtype=float)

        self._metadata = {} if metadata is None else dict(metadata)
        self._name = "Unnamed Cube" if name is None else str(name)
        self._analysis = CubeAnalyzer(self)
        self._preprocess = CubeProcessor(self)
        self._plot = CubePlotter(self)
        self.spectral_axis_name = spectral_axis_name

        self._spatial = SpatialAnalyzer(self)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_data(data: np.ndarray) -> None:
        """
        Validate hyperspectral data.
        """
        if not isinstance(data, np.ndarray):
            raise TypeError("Data must be a NumPy ndarray.")

        if data.ndim != 3:
            raise ValueError("Hyperspectral data must have shape " "(lines, samples, bands).")

    @staticmethod
    def _validate_wavelengths(
        data: np.ndarray,
        wavelengths: np.ndarray | None,
    ) -> None:
        """
        Validate wavelength array.
        """
        if wavelengths is None:
            return

        wavelengths = np.asarray(wavelengths)

        if wavelengths.ndim != 1:
            raise ValueError("Wavelengths must be a one-dimensional array.")

        if len(wavelengths) != data.shape[2]:
            raise ValueError("Number of wavelengths must equal " "the number of spectral bands.")

    @staticmethod
    def _validate_metadata(
        metadata: dict[str, Any] | None,
    ) -> None:
        """
        Validate metadata.
        """
        if metadata is None:
            return

        if not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary.")

    # ------------------------------------------------------------------
    # Core Data
    # ------------------------------------------------------------------

    @property
    def data(self) -> np.ndarray:
        """
        Read-only hyperspectral data.
        """
        view = self._data.view()
        view.flags.writeable = False
        return view

    @property
    def wavelengths(self) -> np.ndarray | None:
        """
        Spectral calibration wavelengths.
        """
        if self._wavelengths is None:
            return None

        view = self._wavelengths.view()
        view.flags.writeable = False
        return view

    @property
    def metadata(self) -> dict[str, Any]:
        """
        Metadata dictionary.
        """
        return self._metadata.copy()

    @property
    def name(self) -> str:
        """
        Dataset name.
        """
        return self._name

    # ------------------------------------------------------------------
    # Basic Properties
    # ------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int, int]:
        """Cube dimensions."""
        return self._data.shape

    @property
    def dtype(self) -> np.dtype:
        """Underlying NumPy data type."""
        return self._data.dtype

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self._data.ndim

    @property
    def size(self) -> int:
        """Total number of elements."""
        return self._data.size

    @property
    def nbytes(self) -> int:
        """Memory occupied in bytes."""
        return self._data.nbytes

    @property
    def memory_usage(self) -> int:
        """Alias for nbytes."""
        return self._data.nbytes

    # ------------------------------------------------------------------
    # Spatial Properties
    # ------------------------------------------------------------------

    @property
    def lines(self) -> int:
        """Number of image lines."""
        return self._data.shape[0]

    @property
    def samples(self) -> int:
        """Number of image samples."""
        return self._data.shape[1]

    @property
    def bands(self) -> int:
        """Number of spectral bands."""
        return self._data.shape[2]

    @property
    def n_pixels(self) -> int:
        """Number of spatial pixels."""
        return self.lines * self.samples

    @property
    def n_voxels(self) -> int:
        """Total number of voxels."""
        return self._data.size

    # ------------------------------------------------------------------
    # Spectral Properties
    # ------------------------------------------------------------------

    @property
    def spectral_range(self) -> tuple[float, float] | None:
        """
        Minimum and maximum wavelength.
        """
        if self._wavelengths is None:
            return None

        return (
            float(self._wavelengths.min()),
            float(self._wavelengths.max()),
        )

    @property
    def spectral_resolution(self) -> float | None:
        """
        Average wavelength spacing.
        """
        if self._wavelengths is None:
            return None

        if len(self._wavelengths) < 2:
            return None

        return float(np.mean(np.diff(self._wavelengths)))

    # ------------------------------------------------------------------
    # Data Type Information
    # ------------------------------------------------------------------

    @property
    def is_float(self) -> bool:
        """True if the cube stores floating-point data."""
        return np.issubdtype(
            self._data.dtype,
            np.floating,
        )

    @property
    def is_integer(self) -> bool:
        """True if the cube stores integer data."""
        return np.issubdtype(
            self._data.dtype,
            np.integer,
        )

    @property
    def plot(self) -> CubePlotter:
        """
        Visualization interface.

        Examples
        --------
        >>> cube.plot.band(50)

        >>> cube.plot.rgb()

        >>> cube.plot.spectrum(100, 200)
        """
        return self._plot

    # ------------------------------------------------------------------
    # Helper Methods
    # ------------------------------------------------------------------

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        """
        Convert bytes to a human-readable string.

        Parameters
        ----------
        num_bytes : int
            Memory size in bytes.

        Returns
        -------
        str
            Human-readable memory size.
        """
        units = ("B", "KB", "MB", "GB", "TB")

        size = float(num_bytes)

        for unit in units:
            if size < 1024.0 or unit == units[-1]:
                return f"{size:.2f} {unit}"
            size /= 1024.0

    # ------------------------------------------------------------------
    # Display Properties
    # ------------------------------------------------------------------

    @property
    def memory_usage_str(self) -> str:
        """
        Human-readable memory usage.
        """
        return self._format_bytes(self.nbytes)

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        """
        Developer representation.
        """
        return (
            f"HyperspectralCube("
            f"shape={self.shape}, "
            f"dtype={self.dtype}, "
            f"name='{self.name}')"
        )

    def __str__(self) -> str:
        """
        Human-readable summary.
        """

        lines = [
            "HyperspectralCube",
            "=" * 50,
            "",
            "Name",
            f"  {self.name}",
            "",
            "Dimensions",
            f"  Lines              : {self.lines}",
            f"  Samples            : {self.samples}",
            f"  Bands              : {self.bands}",
            "",
            "Data",
            f"  Type               : {self.dtype}",
            f"  Memory             : {self.memory_usage_str}",
            "",
        ]

        if self.wavelengths is not None:

            start, stop = self.spectral_range

            resolution = self.spectral_resolution

            lines.extend(
                [
                    "Spectral",
                    f"  Range              : {start:.2f} - {stop:.2f}",
                    f"  Resolution         : {resolution:.4f}",
                    "",
                ]
            )

        lines.extend(
            [
                "Metadata",
                f"  Entries            : {len(self.metadata)}",
            ]
        )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # NumPy Compatibility
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """
        Return the number of image lines.
        """
        return self.lines

    def __iter__(self):
        """
        Iterate over image lines (NumPy-compatible).
        """
        return iter(self._data)

    def __getitem__(self, key):
        """
        NumPy-style indexing.

        Returns
        -------
        numpy.ndarray
            If the result is no longer a hyperspectral cube.

        HyperspectralCube
            If the result remains a 3D hyperspectral cube.
        """
        result = self._data[key]

        if not isinstance(result, np.ndarray):
            return result

        if result.ndim != 3:
            return result

        wavelengths = self._wavelengths

        if wavelengths is not None and isinstance(key, tuple):
            if len(key) >= 3:
                band_key = key[2]

                if isinstance(band_key, slice):
                    wavelengths = wavelengths[band_key]

                elif isinstance(band_key, (list, np.ndarray)):
                    wavelengths = wavelengths[band_key]

        return HyperspectralCube(
            data=result,
            wavelengths=wavelengths,
            metadata=self._metadata.copy(),
            name=f"{self._name} (view)",
        )

    def __array__(self, dtype=None) -> np.ndarray:
        """
        Return the underlying NumPy array.
        """
        if dtype is None:
            return self._data

        return self._data.astype(dtype)

    # ------------------------------------------------------------------
    # Copy & Conversion
    # ------------------------------------------------------------------

    def copy(self) -> HyperspectralCube:
        """
        Return a deep copy of the cube.
        """
        return HyperspectralCube(
            data=self._data.copy(),
            wavelengths=None if self._wavelengths is None else self._wavelengths.copy(),
            metadata=self._metadata.copy(),
            name=self._name,
        )

    def numpy(self) -> np.ndarray:
        """
        Return the underlying NumPy array.
        """
        return self._data

    def astype(self, dtype) -> HyperspectralCube:
        """
        Return a cube with converted data type.
        """
        return HyperspectralCube(
            data=self._data.astype(dtype),
            wavelengths=None if self._wavelengths is None else self._wavelengths.copy(),
            metadata=self._metadata.copy(),
            name=self._name,
        )

        # ------------------------------------------------------------------

    # Scientific Accessors
    # ------------------------------------------------------------------

    def band(self, index: int) -> np.ndarray:
        """
        Return a single spectral band.

        Parameters
        ----------
        index : int
            Band index.

        Returns
        -------
        numpy.ndarray
            2D image.
        """
        return self._data[:, :, index]

    def spectrum(self, line: int, sample: int) -> np.ndarray:
        """
        Return the spectrum of a single pixel.

        Parameters
        ----------
        line : int
            Image line.

        sample : int
            Image sample.

        Returns
        -------
        numpy.ndarray
            Spectral signature.
        """
        return self._data[line, sample, :]

    def pixel(self, line: int, sample: int) -> np.ndarray:
        """
        Alias for spectrum().
        """
        return self.spectrum(line, sample)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def min(self, axis=None, out=None, keepdims=False):
        return self._data.min(axis=axis, out=out, keepdims=keepdims)

    def max(self, axis=None, out=None, keepdims=False):
        return self._data.max(axis=axis, out=out, keepdims=keepdims)

    def mean(self, axis=None, dtype=None, out=None, keepdims=False):
        return self._data.mean(
            axis=axis,
            dtype=dtype,
            out=out,
            keepdims=keepdims,
        )

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False):
        return self._data.std(
            axis=axis,
            dtype=dtype,
            out=out,
            ddof=ddof,
            keepdims=keepdims,
        )

    def sum(self, axis=None, dtype=None, out=None, keepdims=False):
        return self._data.sum(
            axis=axis,
            dtype=dtype,
            out=out,
            keepdims=keepdims,
        )

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def __eq__(self, other) -> bool:
        """
        Compare two hyperspectral cubes.
        """
        if not isinstance(other, HyperspectralCube):
            return False

        if not np.array_equal(self._data, other._data):
            return False

        if self._wavelengths is None:
            if other._wavelengths is not None:
                return False
        else:
            if not np.array_equal(
                self._wavelengths,
                other._wavelengths,
            ):
                return False

        return self._metadata == other._metadata and self._name == other._name

    @property
    def analysis(self) -> CubeAnalyzer:
        """
        Analysis interface.

        Examples
        --------
        >>> cube.analysis.mean()

        >>> cube.analysis.std()

        >>> cube.analysis.max()
        """
        return self._analysis

    # def copy(self):
    #    """
    #    Return a deep copy of the hyperspectral cube.
    #
    #    Returns
    #    -------
    #    HyperspectralCube
    #        An independent copy of the cube.
    #
    #    Examples
    #    --------
    #    >>> cube2 = cube.copy()
    #
    #    >>> cube2.data[0, 0, 0] = 0
    #
    #    >>> np.array_equal(cube.data, cube2.data)
    #    False
    #    """
    #    return copy.deepcopy(self)
    #
    @property
    def preprocess(self) -> CubeProcessor:
        """
        Preprocessing interface.

        Examples
        --------
        >>> cube.preprocess.normalize()

        >>> cube.preprocess.crop()

        >>> cube.preprocess.clip()
        """
        return self._preprocess

    def _new_from_data(
        self,
        data,
        *,
        wavelengths=None,
        spectral_axis_name=None,
        metadata=None,
    ):
        """
        Create a new HyperspectralCube from processed data while preserving
        metadata from the current cube.

        Parameters
        ----------
        data : ndarray
            New hyperspectral data.

        wavelengths : ndarray, optional
            Spectral axis values. If None, the current wavelengths are copied.

        spectral_axis_name : str, optional
            Name of the spectral axis (e.g. "Wavelength",
            "Principal Component", "NMF Component").
            If None, the current spectral axis name is preserved.

        metadata : dict, optional
            Metadata for the new cube. If None, a copy of the current
            metadata is used.

        Returns
        -------
        HyperspectralCube
            New cube containing the processed data.
        """

        if wavelengths is None:
            wavelengths = self.wavelengths.copy() if self.wavelengths is not None else None

        if spectral_axis_name is None:
            spectral_axis_name = getattr(
                self,
                "spectral_axis_name",
                "Wavelength",
            )

        if metadata is None:
            metadata = self.metadata.copy() if self.metadata is not None else {}

        return self.__class__(
            data=data,
            wavelengths=wavelengths,
            spectral_axis_name=spectral_axis_name,
            metadata=metadata,
            name=self.name,
        )

    @property
    def spatial(self):
        """Spatial analysis interface."""
        return self._spatial