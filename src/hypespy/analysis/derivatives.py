
"""
Spectral derivative analysis for HyperspectralSpy.

Calculates first- and second-order spectral derivatives without
automatically smoothing the input data.
"""

import numpy as np


def spectral_derivative(cube, order=1, method="gradient"):
    """
    Calculate spectral derivatives for every pixel in a hyperspectral cube.

    Parameters
    ----------
    cube : HyperspectralCube
        Input cube with dimensions (lines, samples, bands).

    order : int
        Derivative order: 1 or 2.

    method : str
        Currently supports "gradient".

    Returns
    -------
    HyperspectralCube
        New cube containing derivative values.
    """

    if order not in (1, 2):
        raise ValueError("order must be either 1 or 2.")

    if method != "gradient":
        raise ValueError("Currently only method='gradient' is supported.")

    data = np.asarray(cube.data, dtype=np.float64)

    n_bands = data.shape[2]

    if n_bands < 2:
        raise ValueError("At least two spectral bands are required.")

    if order == 2 and n_bands < 3:
        raise ValueError("At least three bands are required for second derivatives.")

    # Use calibrated wavelengths if available.
    if cube.wavelengths is not None:

        spectral_axis = np.asarray(cube.wavelengths, dtype=float)

        if spectral_axis.ndim != 1 or len(spectral_axis) != n_bands:
            raise ValueError("Invalid wavelength axis.")

        if not np.all(np.isfinite(spectral_axis)):
            raise ValueError("Wavelengths must contain finite values.")

        differences = np.diff(spectral_axis)

        if not (
            np.all(differences > 0)
            or np.all(differences < 0)
        ):
            raise ValueError("Wavelengths must be strictly monotonic.")

        axis_name = cube.spectral_axis_name

    else:
        # Fall back to spectral band index.
        spectral_axis = np.arange(n_bands, dtype=float)
        axis_name = "Band index"

    # First derivative: dI/dλ
    first = np.gradient(
        data,
        spectral_axis,
        axis=2,
        edge_order=2 if n_bands >= 3 else 1,
    )

    if order == 1:
        result = first
        derivative_name = f"First derivative ({axis_name})"

    else:
        # Second derivative: d²I/dλ²
        result = np.gradient(
            first,
            spectral_axis,
            axis=2,
            edge_order=2,
        )

        derivative_name = f"Second derivative ({axis_name})"

    metadata = cube.metadata
    metadata["derivative_analysis"] = {
        "method": method,
        "order": order,
        "spectral_axis": axis_name,
        "smoothing_applied": False,
    }

    return cube._new_from_data(
        data=result,
        wavelengths=(
            None if cube.wavelengths is None
            else cube.wavelengths.copy()
        ),
        spectral_axis_name=derivative_name,
        metadata=metadata,
    )


def first_derivative(cube, method="gradient"):
    """Calculate the first spectral derivative."""
    return spectral_derivative(cube, order=1, method=method)


def second_derivative(cube, method="gradient"):
    """Calculate the second spectral derivative."""
    return spectral_derivative(cube, order=2, method=method)
