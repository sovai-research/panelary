"""The estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from panelary.pyra._cluster import _count, _graph, _history, _linear, _partition
from panelary.pyra._cluster import _pyramid as _py

__all__ = ["PyraCluster"]

_WIDTH = 50  # directions kept before the neighbour search
_LARGEST_TOP = 1024
_VOTERS = 15
_RANGE_RATIO = 10.0


@dataclass(frozen=True)
class _Preset:
    neighbours: int = 15
    vote: bool = True  # modularity and average linkage, or average linkage alone
    modularity: bool = True  # how rows move: modularity, or the majority of links


_PRESETS = {
    "balanced": _Preset(),
    "fast": _Preset(neighbours=10, vote=False, modularity=False),
    "broad": _Preset(neighbours=30, vote=False),
}


def _column_scale(x: np.ndarray) -> np.ndarray | None:
    """One over the standard deviation, when the columns are in different units.

    That is when the 90th percentile of their ranges is over ten times the 10th.
    """
    span = x.max(0).astype(np.float64) - x.min(0)
    span = span[span > 0]
    if len(span) < 2:
        return None
    if not np.quantile(span, 0.9) / np.quantile(span, 0.1) > _RANGE_RATIO:
        return None
    sd = x.std(0, dtype=np.float64)
    # The floor keeps nearly constant columns from being blown up into noise.
    floor = 1e-3 * np.median(sd[sd > 0])
    return np.asarray(1.0 / np.maximum(sd, floor), dtype=np.float32)


class PyraCluster:
    """Put rows into groups by who their nearest neighbours are.

    Rows belong together when near neighbours link them, so groups need not be
    round as in k-means. The merging favours compact groups of similar size: it
    can split a dominant or a long, thin group, and absorb a tiny one. The presets
    ``"fast"`` and ``"broad"`` follow long, thin shapes better than the default.

    The default setting is the one measured at https://nogpu.ai/d/clu, where the
    number of groups was given. ``rows="history"`` is a different method, which
    was not part of that comparison.

    Parameters
    ----------
    n_clusters : int, optional
        The number of groups. Give it when you know it. ``None`` estimates it,
        and the estimate says how the data falls apart, which need not match the
        categories you have in mind.
    rows : {"features", "history"}, default "features"
        What a row is. ``"features"`` is a row of columns in any order.
        ``"history"`` is one series on dates shared by all rows, oldest first.
        Series are grouped when they move together: see :func:`~panelary.pyra.cluster`.
    preset : {"balanced", "fast", "broad"}, default "balanced"
        For ``rows="features"``. ``"balanced"`` links each row to its 15 nearest
        and lets two ways of merging vote. ``"fast"`` uses 10 links and one way of
        merging. ``"broad"`` uses 30 links and one way of merging, and costs more.
    half_life : float, optional
        For ``rows="history"``: a date this many dates back counts half as much as
        the last one. Defaults to a quarter of the dates. ``math.inf`` makes all
        dates count the same.
    max_clusters : int, default 32
        The most groups an estimate may return. Ignored when ``n_clusters`` is set.
    random_state : int, default 0
        Seed. The same data, seed and library versions give the same groups.

    Attributes
    ----------
    labels_ : numpy.ndarray
        The group of each row, ``0`` to ``n_clusters_ - 1``. The numbers are names
        without an order, and another fit may hand them out differently.
    n_clusters_ : int
        The number of groups.
    group_rule_ : str
        Where that number comes from: ``"given"``, or for an estimate
        ``"components"`` (the neighbour graph is in separate pieces),
        ``"modularity"`` (further merging stopped paying), ``"gap"`` (a clear jump
        in the distance between merged groups), ``"size"`` (no clear jump: about
        the square root of half the number of series) or ``"single"``.

    Raises
    ------
    ValueError
        For missing or infinite values in a table, a series with fewer than three
        values or without any change, or more groups than rows.
    ImportError
        If SciPy is missing (``pip install 'panelary[pyra]'``).

    See Also
    --------
    pn.pyra.cluster : one group per entity of a panel.

    Notes
    -----
    A table is standardised if its columns are in very different units, reduced to
    at most 50 principal components, and turned into a graph of nearest neighbours.
    The graph is shrunk by joining each node with its nearest one until about a
    thousand are left. Those are merged into the groups, and the groups are handed
    back down the levels, moving nodes that fit better elsewhere.

    It builds on UMAP's link weights (McInnes, Healy and Melville, 2018), FINCH
    (Sarfraz, Sharma and Stiefelhagen, 2019), greedy modularity (Clauset, Newman
    and Moore, 2004) and Genie (Gagolewski, Bartoszuk and Cena, 2016).

    Leak-safety
    -----------
    ``fit`` reads every row it gets, so fit on the training rows only. ``predict``
    changes nothing in the fit and places each new row on its own.

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraCluster
    >>> rng = np.random.default_rng(0)
    >>> centre = np.repeat([[0, 0], [6, 0], [0, 6]], 50, axis=0)
    >>> x = centre + rng.normal(size=(150, 2))
    >>> model = PyraCluster(3).fit(x)
    >>> np.bincount(model.labels_).tolist()
    [50, 50, 50]
    >>> bool((model.predict(x[:5]) == model.labels_[:5]).all())
    True
    """

    def __init__(
        self,
        n_clusters: int | None = None,
        *,
        rows: str = "features",
        preset: str = "balanced",
        half_life: float | None = None,
        max_clusters: int = 32,
        random_state: int = 0,
    ) -> None:
        if rows not in ("features", "history"):
            raise ValueError(f"rows must be 'features' or 'history', got {rows!r}")
        if preset not in _PRESETS:
            raise ValueError(f"preset must be one of {list(_PRESETS)}, got {preset!r}")
        if rows == "history" and preset != "balanced":
            raise ValueError("preset applies to rows='features'")
        if rows == "features" and half_life is not None:
            raise ValueError("half_life applies to rows='history'")
        if half_life is not None and not half_life > 0:
            raise ValueError(f"half_life must be positive, got {half_life}")
        for name, value in (("n_clusters", n_clusters), ("max_clusters", max_clusters)):
            if value is not None and not (
                isinstance(value, (int, np.integer)) and value >= 1
            ):
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        self.n_clusters = n_clusters
        self.rows = rows
        self.preset = preset
        self.half_life = half_life
        self.max_clusters = max_clusters
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> PyraCluster:
        """Group the rows of ``X``. ``y`` is ignored.

        Parameters
        ----------
        X : array-like
            Rows by columns. For ``rows="history"`` series by dates, or series by
            dates by channels, with NaN where a value is missing.

        Returns
        -------
        PyraCluster
            The fitted model.
        """
        x = self._read(X)
        k = self.n_clusters
        if k is not None and k > len(x):
            raise ValueError(f"n_clusters={k}, but there are only {len(x)} rows")
        # Products near the edge of float32 set flags that say nothing about the
        # result. What could go wrong is checked where it would.
        with np.errstate(all="ignore"):
            if self.rows == "history":
                self._fit_history(x)
            else:
                self._fit_table(x)
        self.n_clusters_ = int(self.labels_.max()) + 1
        return self

    def fit_predict(self, X: Any, y: Any = None) -> np.ndarray:
        """Fit and return ``labels_``."""
        return self.fit(X).labels_

    def predict(self, X: Any) -> np.ndarray:
        """The group of each new row, from the fit as it stands.

        A row of a table takes the group with the most weight among its 15 nearest
        fitted rows, closer ones counting more. A history must cover the same dates
        as the fit, and goes to the nearest group.

        Parameters
        ----------
        X : array-like
            As in :meth:`fit`, with the same columns or dates.

        Returns
        -------
        numpy.ndarray
            One group number per row.
        """
        if not hasattr(self, "labels_"):
            raise RuntimeError("Call fit before predict")
        x = self._read(X, self._shape)
        with np.errstate(all="ignore"):
            if self.rows == "history":
                return self._rule.predict(self._standardise(x))
            return self._vote(x)

    # --- input ---------------------------------------------------------------

    def _read(self, X: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
        try:
            with np.errstate(over="ignore"):
                x = np.ascontiguousarray(np.asarray(X), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("Expected an array of numbers") from exc
        if self.rows == "history":
            if shape is None or len(x):
                x = _history.cube(x)
        elif x.ndim != 2 or not x.shape[1] or (shape is None and not len(x)):
            raise ValueError(f"Expected rows by columns, got shape {x.shape}")
        elif np.isnan(x).any():
            raise ValueError("Missing values. Fill them or drop those rows first.")
        elif not np.isfinite(x).all():
            raise ValueError("Infinite values, or too large for single precision")
        if shape is not None and len(x) and x.shape[1:] != shape:
            raise ValueError(f"Expected rows of shape {shape}, got {x.shape[1:]}")
        self._shape = x.shape[1:] if shape is None else shape
        return x

    # --- histories -----------------------------------------------------------

    def _standardise(self, x: np.ndarray) -> np.ndarray:
        if not len(x):
            return np.empty((0, len(self._rule.weight)), np.float32)
        z, ok = _history.standardise(x, self._decay)
        if not ok.all():
            raise ValueError(
                f"Rows {np.flatnonzero(~ok)[:10].tolist()} have fewer than three "
                "values, or do not change. Leave them out."
            )
        return z

    def _fit_history(self, x: np.ndarray) -> None:
        self._decay = _history.recency(x.shape[1], self.half_life)
        self._rule, self.labels_, self.group_rule_ = _history.fit(
            self._standardise(x),
            self.n_clusters,
            cap=self.max_clusters,
            seed=self.random_state,
        )

    # --- tables --------------------------------------------------------------

    def _project(self, x: np.ndarray) -> np.ndarray:
        if self._scale is not None:
            x = x * self._scale
        return self._projection.transform(x)

    def _fit_table(self, x: np.ndarray) -> None:
        n, seed = len(x), self.random_state
        preset = _PRESETS[self.preset]
        same = bool(np.all(x == x[0]))
        self._scale = _column_scale(x)
        k, how, peak = self._how_many(x, preset, same)
        if same and k > 1:
            raise ValueError("All rows are the same, so there is only one group")
        scaled = x if self._scale is None else x * self._scale
        if not np.isfinite(np.einsum("ij,ij->", scaled, scaled)):
            raise ValueError("Values too large for single precision. Rescale them.")
        self._z, self._projection = _linear.fit(scaled, _WIDTH, seed)
        self.group_rule_ = how
        if k == 1:
            self.labels_ = np.zeros(n, np.int64)
            return
        if not np.einsum("ij,ij->", self._z, self._z) > 0:
            raise ValueError("Values too small for single precision. Rescale them.")

        idx, dist = _graph.neighbours(self._z, min(preset.neighbours, n - 1), seed)
        pyramid = _py.build(
            self._z,
            idx,
            _graph.links(idx, dist),
            largest=max(_LARGEST_TOP, 4 * k),
            smallest=_py.SMALLEST_TOP if peak else max(_py.SMALLEST_TOP, k),
            seed=seed,
        )
        top, pieces = _py.connect(pyramid.graph[-1], pyramid.centre)
        if peak and 1 < pieces <= k:
            k, peak, self.group_rule_ = pieces, False, "components"
        if len(pyramid.mass) == k and not peak:
            label = np.arange(k)
        else:
            merge = _partition.by_vote if preset.vote else _partition.by_average
            options = {"peak": True} if peak else {}
            label = merge(top.toarray(), pyramid.mass, k, **options)
        self.labels_ = _partition.carry_down(
            pyramid, label, modularity=preset.modularity, seed=seed
        )

    def _how_many(
        self, x: np.ndarray, preset: _Preset, same: bool
    ) -> tuple[int, str, bool]:
        """The count or its cap, where it comes from, and whether it is a cap."""
        if self.n_clusters is not None:
            return self.n_clusters, "given", False
        cap = min(len(x), self.max_clusters)
        if same or cap == 1:
            return 1, "single", False
        if preset.vote and len(x) > preset.neighbours + 1:
            return cap, "modularity", True
        z = x if self._scale is None else x * self._scale
        k = _count.estimate(z, cap, self.random_state)
        return k, "gap" if k > 1 else "single", False

    def _vote(self, x: np.ndarray) -> np.ndarray:
        z, label = self._z, self.labels_
        new = self._project(x)
        k = min(_VOTERS, len(z))
        sq = np.einsum("ij,ij->i", z, z)
        out = np.empty(len(new), np.int64)
        for a in range(0, len(new), 2048):
            q = new[a : a + 2048]
            d = sq[None, :] - 2.0 * (q @ z.T)
            near = np.argpartition(d, k - 1, axis=1)[:, :k]
            d = np.take_along_axis(d, near, 1) + np.einsum("ij,ij->i", q, q)[:, None]
            weight = 1.0 / (np.sqrt(np.maximum(d, 0.0)) + 1e-6)
            votes = np.zeros((len(q), self.n_clusters_))
            np.add.at(votes, (np.arange(len(q))[:, None], label[near]), weight)
            out[a : a + 2048] = votes.argmax(1)
        return out
