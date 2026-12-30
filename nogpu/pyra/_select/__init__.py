"""Choose the columns that help predict a target: :class:`PyraSelect`, :func:`~nogpu.pyra.select`."""

from __future__ import annotations

from nogpu.pyra._select._model import PyraSelect
from nogpu.pyra._select._panel import select

__all__ = ["PyraSelect", "select"]
