"""PyraCluster: put similar rows, or similar histories, into groups.

======================  =====================================================
``_model``              :class:`PyraCluster`, the estimator
``_panel``              :func:`~panelary.pyra.cluster`, one group per entity of a panel
``_linear``             the projection onto at most 50 directions
``_graph``              nearest neighbours and the weights of the links
``_pyramid``            the graph, shrunk step by step
``_partition``          the small top graph split into groups, and the moves
``_history``            groups of series that move together
``_count``              how many groups, when nobody says
======================  =====================================================
"""

from __future__ import annotations

from panelary.pyra._cluster._model import PyraCluster
from panelary.pyra._cluster._panel import cluster

__all__ = ["PyraCluster", "cluster"]
