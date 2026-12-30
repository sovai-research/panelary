"""Thin re-export of the shared schedule (coordination note D1).

``nogpu.covariance.Schedule`` / ``Refit`` are the objects defined in
:mod:`nogpu.core._schedule`; there is no covariance-specific schedule.
"""

from __future__ import annotations

from nogpu.core._schedule import Refit, Schedule

__all__ = ["Refit", "Schedule"]
