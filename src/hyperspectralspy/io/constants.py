"""
Constants used by the HyperspectralSpy IO package.

This module centralizes file format constants and lookup tables
used by the supported hyperspectral readers.
"""

from __future__ import annotations

import numpy as np

# =============================================================================
# ENVI DATA TYPES
# =============================================================================
#
# Mapping between ENVI "data type" identifiers and NumPy dtypes.
#
# Reference:
# ENVI Header Format Specification
#
# =============================================================================

ENVI_DTYPE_MAP = {
    1: np.uint8,
    2: np.int16,
    3: np.int32,
    4: np.float32,
    5: np.float64,
    6: np.complex64,
    9: np.complex128,
    12: np.uint16,
    13: np.uint32,
    14: np.int64,
    15: np.uint64,
}


# =============================================================================
# ENVI INTERLEAVE FORMATS
# =============================================================================

SUPPORTED_INTERLEAVES = (
    "bil",
    "bsq",
    "bip",
)


# =============================================================================
# REQUIRED ENVI HEADER FIELDS
# =============================================================================

REQUIRED_HEADER_FIELDS = (
    "lines",
    "samples",
    "bands",
    "interleave",
    "data type",
    "wavelength",
)


# =============================================================================
# DEFAULTS
# =============================================================================

DEFAULT_BYTE_ORDER = 0
