"""Choose the columns that help predict a target: :class:`PyraSelect`, :func:`~panelary.pyra.select`."""

from __future__ import annotations

from panelary.pyra._select._model import PyraSelect
from panelary.pyra._select._panel import select

__all__ = ["PyraSelect", "select"]
