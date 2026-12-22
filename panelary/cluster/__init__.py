"""Leak-safe panel clustering for Panelary.

Two clustering modes, both honouring the
:class:`~panelary.core.protocol.PanelEstimator` contract (fit-on-train,
frozen state, per-fold refit under purged CV):

* :class:`KShapeClusterer` -- mode (b): cluster each entity's **time-series
  shape** with the numpy k-Shape engine and emit, per ``(entity, time)`` row,
  the Shape-Based Distance to each learned centroid plus a hard cluster label.
* :class:`CrossSectionalClusterer` -- mode (a): cluster **entities by their
  same-date feature vectors** with scikit-learn (KMeans / agglomerative), scaler
  and centres fit on the training rows only.

Also exported: :func:`sbd` / :func:`ncc` (numpy Shape-Based-Distance /
normalized-cross-correlation utilities) and :func:`k_from_n_entities` (the
cluster-count heuristic).

Ported from Sov.ai's ``core_kshape.py`` / ``clustering.py`` (first-party; reuse
authorized) with the original leaks removed -- see :mod:`._tensor`.

The numerical implementations load on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from panelary._internal._exports import deferred_exports as _deferred_exports

if TYPE_CHECKING:
    from panelary.cluster._kshape import ncc, sbd
    from panelary.cluster.cross_sectional import CrossSectionalClusterer
    from panelary.cluster.kshape import KShapeClusterer, k_from_n_entities

__all__ = [
    "KShapeClusterer",
    "k_from_n_entities",
    "ncc",
    "sbd",
    "CrossSectionalClusterer",
]

__getattr__, __dir__ = _deferred_exports(
    globals(),
    {
        "_kshape": ("ncc", "sbd"),
        "kshape": ("KShapeClusterer", "k_from_n_entities"),
        "cross_sectional": ("CrossSectionalClusterer",),
    },
)
