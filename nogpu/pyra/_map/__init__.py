"""PyraMap: a 2-D map of complex data, on one CPU."""

from nogpu.pyra._map._model import PyraMap as PyraMap
from nogpu.pyra._map._panel import map as map

__all__ = ["PyraMap", "map"]
