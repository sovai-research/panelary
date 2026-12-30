"""PyraForecast: forecast many series at once, with a mean and an 80% range."""

from __future__ import annotations

from nogpu.pyra._forecast._model import PyraForecast
from nogpu.pyra._forecast._panel import forecast

__all__ = ["PyraForecast", "forecast"]
