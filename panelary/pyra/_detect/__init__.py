"""Odd readings and sudden changes.

:class:`PyraDetect` scores a finished recording and reads all of it.
:class:`PyraMonitor` watches a live stream and only ever looks back.
"""

from panelary.pyra._detect._live import PyraMonitor
from panelary.pyra._detect._offline import PyraDetect
from panelary.pyra._detect._panel import detect, monitor

__all__ = ["PyraDetect", "PyraMonitor", "detect", "monitor"]
