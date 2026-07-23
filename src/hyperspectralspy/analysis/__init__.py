"""
Analysis module for HyperspectralSpy.

This module provides analysis routines for hyperspectral data,
including:

- Statistical analysis
- Spectral analysis
- Spatial analysis
- Future machine learning utilities

The primary interface is the CubeAnalyzer class, which is accessed
through:

>>> cube.analysis.mean()
>>> cube.analysis.std()
>>> cube.analysis.histogram()
"""

from .analyzer import CubeAnalyzer



__all__ = [
    "CubeAnalyzer",
]
