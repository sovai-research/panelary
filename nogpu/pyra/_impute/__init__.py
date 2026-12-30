"""PyraImpute: fill gaps in time series from the past only."""

from __future__ import annotations

from nogpu.pyra._impute._model import PyraImpute as PyraImpute
from nogpu.pyra._impute._panel import impute as impute

__all__ = ["PyraImpute", "impute"]
