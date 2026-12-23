
from .circular import detect_circular_film
from .roi import extract_roi


class SpatialAnalyzer:

    def __init__(self, cube):
        self._cube = cube

    def detect_circle(self, **kwargs):
        return detect_circular_film(self._cube, **kwargs)

    def roi(self, **kwargs):
        return extract_roi(self._cube, **kwargs)
