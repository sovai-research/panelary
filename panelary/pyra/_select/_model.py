"""The column ranking: evidence per column first, then what each one adds."""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary.pyra._array import matrix
from panelary.pyra._change._blocks import unit
from panelary.pyra._select._evidence import (
    BINS,
    class_codes,
    class_weights,
    for_classes,
    for_numbers,
)
from panelary.pyra._select._interactions import find_group, hidden_pairs
from panelary.pyra._select._order import Choice, by_copies, by_ridge, by_steps
from panelary.pyra._select._screen import first_cut

#: Rows the ranking reads at most, for classes and for numbers.
CLASS_ROWS = 1536
NUMBER_ROWS = 4096
#: From this many columns on, a ridge fit replaces the step by step search.
WIDE = 4096


def _is_whole(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


class PyraSelect:
    """Rank columns by how much they help to predict a target.

    Every column is scored alone, with a straight line and with bins, so that a
    bent or a stepped link counts too. Then columns are picked one by one: a
    column that repeats what is already picked loses most of its score. When no
    column stands out alone, pairs are checked as well.

    Parameters
    ----------
    k : int, default 10
        How many columns to choose.
    classification : bool, optional
        Whether the target holds classes. By default, text and true/false targets
        do and decimal targets do not. A target of whole numbers can be either,
        so there you have to say.
    class_weight : {"balanced"}, optional
        ``"balanced"`` gives rare classes as much say as common ones. By default
        they get more than their share, but less than that. Classes only.
    interaction_order : {2, 3}, optional
        Search harder for one pair, or one group of up to three columns, that
        only works together, such as the sign of a product. Slower.
    screen_size : int, optional
        For tables with thousands of columns: rank only the ``screen_size``
        columns whose class means differ most. It misses columns that only work
        together. Classes only, and not with ``interaction_order``.

    Attributes
    ----------
    indices_ : ndarray of int
        The chosen columns, best first. Constant columns are never chosen, so
        there can be fewer than ``k``.
    scores_ : ndarray of float, shape (n_columns,)
        How much each column says about the target alone, before overlap. The
        scale depends on the data: compare columns within one fit only. Columns
        that ``screen_size`` left out score ``-inf``.
    params_ : dict
        ``rule`` (``"stepwise"``; ``"copies"`` when a column nearly equals the
        target; ``"ridge"`` from 4,096 columns up), the number of ``rows``, how
        many were ``sampled``, and the group an ``interaction`` search found.

    Leak-safety
    -----------
    **Supervised**: the choice depends on the target of every row passed to
    :meth:`fit`, and on nothing else. Fit it on training rows only, again inside
    each fold. A choice made once on the whole table has already seen the test
    rows.

    Notes
    -----
    With more than 1,536 rows (classes) or 4,096 rows (numbers), the ranking reads
    a random sample of that size, drawn with a fixed seed: the same rows in the
    same order give the same answer. Missing and infinite cells count as the
    column's median, and :meth:`transform` leaves them as they were.

    For classes, the defaults are the settings measured at https://nogpu.ai/d/fs.
    Numeric targets were not part of that test.

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraSelect
    >>> x = np.random.default_rng(0).normal(size=(500, 8))
    >>> y = x[:, 2] + x[:, 5] ** 2 > 1
    >>> model = PyraSelect(k=2).fit(x, y)
    >>> sorted(model.indices_.tolist())
    [2, 5]
    >>> model.transform(x).shape
    (500, 2)
    """

    indices_: np.ndarray
    scores_: np.ndarray
    params_: dict[str, Any]

    def __init__(
        self,
        k: int = 10,
        *,
        classification: bool | None = None,
        class_weight: str | None = None,
        interaction_order: int | None = None,
        screen_size: int | None = None,
    ) -> None:
        if not _is_whole(k) or k < 1:
            raise ValueError(f"`k` must be a whole number from 1 up, got {k!r}")
        if class_weight not in (None, "balanced"):
            raise ValueError("`class_weight` must be None or 'balanced'")
        if interaction_order not in (None, 2, 3):
            raise ValueError("`interaction_order` must be None, 2 or 3")
        if screen_size is not None:
            if not _is_whole(screen_size) or screen_size < k:
                raise ValueError("`screen_size` must be a whole number of at least `k`")
            if interaction_order is not None:
                raise ValueError(
                    "`screen_size` drops columns that only work together: use it "
                    "without `interaction_order`"
                )
        self.k = int(k)
        self.classification = classification
        self.class_weight = class_weight
        self.interaction_order = interaction_order
        self.screen_size = screen_size

    def __repr__(self) -> str:
        return (
            f"PyraSelect(k={self.k}, classification={self.classification}, "
            f"class_weight={self.class_weight!r}, "
            f"interaction_order={self.interaction_order}, "
            f"screen_size={self.screen_size})"
        )

    def fit(self, x: Any, y: Any) -> PyraSelect:
        """Choose columns from training rows.

        Parameters
        ----------
        x : array-like, shape (n_rows, n_columns)
            Training rows, as numbers. Missing cells are allowed.
        y : array-like, shape (n_rows,)
            The target of each row. Missing targets are refused.

        Returns
        -------
        PyraSelect
            The fitted model itself.
        """
        # One memory layout, so that the last digits never depend on the container.
        x = np.ascontiguousarray(matrix(x, finite=False))
        y = np.asarray(y)
        n, d = x.shape
        if y.shape != (n,):
            raise ValueError(f"Expected one target per row: {n}, got shape {y.shape}")
        if n < 4:
            raise ValueError(f"PyraSelect needs at least 4 rows, got {n}")
        if self.k > d:
            raise ValueError(f"`k`={self.k} exceeds the number of columns ({d})")
        counts = None
        if self._holds_classes(y):
            y, counts = class_codes(y)
            if not 1 < len(counts) < n:
                raise ValueError(
                    f"The target has {len(counts)} classes in {n} rows: expected at "
                    "least two, and fewer than rows"
                )
        elif y.min() == y.max():
            raise ValueError("The target is constant")
        finite = np.isfinite(x)
        if not finite.all():
            x = x.copy()
            for j in np.flatnonzero(~finite.all(0)):
                seen = finite[:, j]
                x[~seen, j] = np.median(x[seen, j]) if seen.any() else 0
        self._features = d
        if counts is not None and self.screen_size is not None and d > self.screen_size:
            pool, screened = first_cut(x, y, counts, int(self.screen_size))
            chosen, scores, self._records = self._rank(x[:, pool], y, counts)
            self.indices_ = pool[chosen]
            self.scores_ = np.full(d, -np.inf)
            self.scores_[pool] = scores
            self.params_["screened"] = len(pool)
            for record, j in zip(self._records, self.indices_, strict=True):
                record.update(column=int(j), screen=float(screened[j]))
        else:
            self.indices_, self.scores_, self._records = self._rank(x, y, counts)
        if not len(self.indices_):
            raise ValueError("Every column is constant: there is nothing to choose")
        return self

    def _holds_classes(self, y: np.ndarray) -> bool:
        kind = y.dtype.kind
        if kind == "f" and not np.isfinite(y).all():
            raise ValueError(
                "The target has missing or infinite values: drop those rows"
            )
        if kind == "O" and any(v is None or v != v for v in y):
            raise ValueError("The target has missing values: drop those rows")
        if kind not in "biufOUS":
            raise ValueError(f"Cannot predict a target of type {y.dtype}")
        classes = self.classification
        if classes is None:
            if kind in "iu":
                raise ValueError(
                    "The target holds whole numbers: say whether they are classes "
                    "(`classification=True`) or amounts (`classification=False`)"
                )
            classes = kind in "bOUS"
        if not classes:
            if kind in "OUS":
                raise ValueError("`classification=False` needs a numeric target")
            if self.class_weight is not None:
                raise ValueError("`class_weight` needs a target with classes")
            if self.screen_size is not None:
                raise ValueError("`screen_size` needs a target with classes")
        return bool(classes)

    def _rank(self, x: np.ndarray, y: np.ndarray, counts: np.ndarray | None) -> Choice:
        """Order the columns. ``counts`` holds the class sizes, if ``y`` has classes."""
        rows, d = x.shape
        k = min(self.k, d)
        cap = NUMBER_ROWS if counts is None else CLASS_ROWS
        take = None
        if rows > cap:
            take = np.random.default_rng(27).choice(rows, cap, replace=False)
            x, y = x[take], y[take]
            if y.min() == y.max():
                raise ValueError(
                    f"The target is constant in the {cap:,} sampled rows: all but one "
                    "of its values are too rare to rank columns by"
                )
        x = unit(x)
        n = len(x)
        self.params_ = {"rule": "stepwise", "rows": rows, "sampled": n}
        if counts is None:
            z = unit(y.astype(float)[:, None])
            z = z - z.mean()
            z = z / np.sqrt((z * z).sum() / n)
            evidence = for_numbers(x, z)
            if evidence.line.max() > 0.99:
                choice = by_copies(evidence, z, k, take)
                if choice is not None:
                    self.params_["rule"] = "copies"
                    return choice
        else:
            share = counts / rows
            sampled = np.bincount(y.astype(np.intp, copy=False), minlength=len(share))
            if sampled.min():  # else keep the full shares: a rare class is missing
                share = sampled / n
            weights = class_weights(share, self.class_weight == "balanced")
            z = (np.eye(len(share))[y.astype(np.intp, copy=False)] - share) * weights
            evidence = for_classes(x, y, share, weights)
        if self.interaction_order is not None and k >= 2:
            evidence.group, evidence.gain = find_group(
                evidence.a, z, min(k, self.interaction_order)
            )
            self.params_["interaction"] = evidence.group
        # Pairs that no column shows alone. Only when nothing stands out: with many
        # pairs in the race, some look good by luck.
        weak = n * evidence.alone.max() < 2 * np.log(d) + BINS
        if k >= 2 and 1 < d <= 512 and weak:
            evidence.pair = hidden_pairs(evidence.a, z)
        if d >= WIDE:
            self.params_["rule"] = "ridge"
            return by_ridge(evidence, z, k)
        return by_steps(evidence, k, counts is not None)

    def transform(self, x: Any) -> np.ndarray:
        """The chosen columns of ``x``, best first, with their values untouched."""
        if not hasattr(self, "indices_"):
            raise ValueError("Call `fit` before `transform`")
        x = matrix(x, finite=False)
        if x.shape[1] != self._features:
            raise ValueError(f"Expected {self._features} columns, got {x.shape[1]}")
        chosen: np.ndarray = x[:, self.indices_]
        return chosen

    def explain(self) -> list[dict[str, Any]]:
        """One record per chosen column, best first, with what counted for it.

        ``linear`` and ``bins`` are its evidence alone and ``redundancy`` is the
        share of it that earlier picks already explain.
        """
        return [dict(record) for record in self._records]
