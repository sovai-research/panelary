"""Pyra: fast CPU models for the everyday jobs of time series and tables.

Nine models that need one ordinary CPU and no GPU. Each is one class with one
default setting, and all but the last are also one function that takes a panel::

    import panelary as pn

    pn.pyra.impute(df, entity="sensor", time="hour")

========================  =====================  =====================================
Job                       Model                  On a panel
========================  =====================  =====================================
Fill gaps                 :class:`PyraImpute`    :func:`~panelary.pyra.impute`
Group similar things      :class:`PyraCluster`   :func:`~panelary.pyra.cluster`
Map complex data          :class:`PyraMap`       :func:`~panelary.pyra.map`
Forecast                  :class:`PyraForecast`  :func:`~panelary.pyra.forecast`
Spot odd readings         :class:`PyraDetect`    :func:`~panelary.pyra.detect`
Watch a live stream       :class:`PyraMonitor`   :func:`~panelary.pyra.monitor`
Spot a sudden change      :class:`PyraChange`    :func:`~panelary.pyra.change`
Choose useful columns     :class:`PyraSelect`    :func:`~panelary.pyra.select`
Predict from a table      :class:`PyraBoost`     fit and predict on a table
========================  =====================  =====================================

They were developed at `NoGPU <https://nogpu.ai>`_, which measures them against
the best published CPU and GPU methods, losses included.

``pip install 'panelary[pyra]'`` covers the first eight, ``'panelary[pyraboost]'``
adds the last. Nothing here is imported until its name is first used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from panelary._internal._exports import deferred_exports as _deferred_exports

if TYPE_CHECKING:
    from panelary.pyra._boost import PyraBoost as PyraBoost
    from panelary.pyra._change import PyraChange as PyraChange
    from panelary.pyra._change import change as change
    from panelary.pyra._cluster import PyraCluster as PyraCluster
    from panelary.pyra._cluster import cluster as cluster
    from panelary.pyra._detect import PyraDetect as PyraDetect
    from panelary.pyra._detect import PyraMonitor as PyraMonitor
    from panelary.pyra._detect import detect as detect
    from panelary.pyra._detect import monitor as monitor
    from panelary.pyra._forecast import PyraForecast as PyraForecast
    from panelary.pyra._forecast import forecast as forecast
    from panelary.pyra._impute import PyraImpute as PyraImpute
    from panelary.pyra._impute import impute as impute
    from panelary.pyra._map import PyraMap as PyraMap
    from panelary.pyra._map import map as map
    from panelary.pyra._select import PyraSelect as PyraSelect
    from panelary.pyra._select import select as select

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
