"""
HyperspectralSpy Input/Output Module
====================================

This package provides readers for supported hyperspectral data formats.

Currently supported
-------------------
- ENVI (.hdr + .bil/.bsq/.bip)

Future support
--------------
- HDF5
- TIFF
- NumPy
- NeXus
"""

from .envi import ENVIReader

__all__ = [
    "ENVIReader",
]
