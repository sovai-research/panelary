"""Pyra: fast CPU models for the everyday jobs of time series and tables.

Nine models that need one ordinary CPU and no GPU. Each is one class with one
default setting, and all but the last are also one function that takes a panel::

    import nogpu as pn

    pn.pyra.impute(df, entity="sensor", time="hour")

========================  =====================  =====================================
Job                       Model                  On a panel
========================  =====================  =====================================
Fill gaps                 :class:`PyraImpute`    :func:`~nogpu.pyra.impute`
Group similar things      :class:`PyraCluster`   :func:`~nogpu.pyra.cluster`
Map complex data          :class:`PyraMap`       :func:`~nogpu.pyra.map`
Forecast                  :class:`PyraForecast`  :func:`~nogpu.pyra.forecast`
Spot odd readings         :class:`PyraDetect`    :func:`~nogpu.pyra.detect`
Watch a live stream       :class:`PyraMonitor`   :func:`~nogpu.pyra.monitor`
Spot a sudden change      :class:`PyraChange`    :func:`~nogpu.pyra.change`
Choose useful columns     :class:`PyraSelect`    :func:`~nogpu.pyra.select`
Predict from a table      :class:`PyraBoost`     fit and predict on a table
========================  =====================  =====================================

They were developed at `NoGPU <https://nogpu.ai>`_, which measures them against
the best published CPU and GPU methods, losses included.

``pip install 'nogpu[pyra]'`` covers the first eight, ``'nogpu[pyraboost]'``
adds the last. Nothing here is imported until its name is first used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from nogpu._internal._exports import deferred_exports as _deferred_exports

if TYPE_CHECKING:
    from nogpu.pyra._boost import PyraBoost as PyraBoost
    from nogpu.pyra._change import PyraChange as PyraChange
    from nogpu.pyra._change import change as change
    from nogpu.pyra._cluster import PyraCluster as PyraCluster
    from nogpu.pyra._cluster import cluster as cluster
    from nogpu.pyra._detect import PyraDetect as PyraDetect
    from nogpu.pyra._detect import PyraMonitor as PyraMonitor
    from nogpu.pyra._detect import detect as detect
    from nogpu.pyra._detect import monitor as monitor
    from nogpu.pyra._forecast import PyraForecast as PyraForecast
    from nogpu.pyra._forecast import forecast as forecast
    from nogpu.pyra._impute import PyraImpute as PyraImpute
    from nogpu.pyra._impute import impute as impute
    from nogpu.pyra._map import PyraMap as PyraMap
    from nogpu.pyra._map import map as map
    from nogpu.pyra._select import PyraSelect as PyraSelect
    from nogpu.pyra._select import select as select

__all__ = [
    "PyraBoost",
    "PyraChange",
    "PyraCluster",
    "PyraDetect",
    "PyraForecast",
    "PyraImpute",
    "PyraMap",
    "PyraMonitor",
    "PyraSelect",
    "change",
    "cluster",
    "detect",
    "forecast",
    "impute",
    "map",
    "monitor",
    "select",
]

__getattr__, __dir__ = _deferred_exports(
    globals(),
    {
        "_boost": ("PyraBoost",),
        "_change": ("PyraChange", "change"),
        "_cluster": ("PyraCluster", "cluster"),
        "_detect": ("PyraDetect", "PyraMonitor", "detect", "monitor"),
        "_forecast": ("PyraForecast", "forecast"),
        "_impute": ("PyraImpute", "impute"),
        "_map": ("PyraMap", "map"),
        "_select": ("PyraSelect", "select"),
    },
)
