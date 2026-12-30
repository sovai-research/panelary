"""Inspect how many tree predicates can be shared across adjacent scenarios."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


class GroupedLeaves(NamedTuple):
    """One leaf per row and tree, plus ordinary and shared predicate counts."""

    leaves: NDArray[np.int64]
    comparisons: int
    grouped_comparisons: int


def grouped_leaves(
    data: ArrayLike,
    *,
    forest: Any,
    group_size: int,
    shared: Sequence[int],
) -> GroupedLeaves:
    """Evaluate adjacent scenarios of a fitted numeric scikit-learn forest.

    Parameters
    ----------
    data
        Finite numeric rows in groups of equal size. The last group may
        be shorter. Row order is preserved.
    forest
        A fitted RandomForest or ExtraTrees classifier or regressor. Use
        a model fitted exclusively on the eligible training fold.
    group_size
        Maximum number of adjacent rows for a single scenario group.
    shared
        Zero-based feature indices with identical values within each group.
        These are checked before sharing their branches. Pass an empty list
        for the ordinary traversal control.

    Returns
    -------
    GroupedLeaves
        Integer leaf IDs in estimator order, ordinary predicate count and
        shared predicate count. Counts exclude input checks and masking.
        This is a diagnostic for potential work savings, not a latency estimate.

    Raises
    ------
    ValueError
        For non-finite inputs, invalid groups or violated shared features.

    Leak-safety
    -----------
    No fit or calibration. Each row follows its own path. Only identical
    predicates within the supplied groups can be evaluated jointly.
    """
    from ._internal._deps import require

    require("sklearn", feature="grouped tree traversal")
    # Resolve the ensemble submodule only when this optional operation is used.
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )

    if not isinstance(
        forest,
        (
            RandomForestClassifier,
            RandomForestRegressor,
            ExtraTreesClassifier,
            ExtraTreesRegressor,
        ),
    ) or not hasattr(forest, "estimators_"):
        raise ValueError("Pass a fitted RandomForest or ExtraTrees estimator")
    if (
        not isinstance(group_size, int)
        or isinstance(group_size, bool)
        or group_size < 1
    ):
        raise ValueError("group_size must be a positive integer")
    raw = np.asarray(data)
    if (
        raw.ndim != 2
        or not len(raw)
        or raw.shape[1] != forest.n_features_in_
        or raw.dtype.kind not in "biuf"
    ):
        raise ValueError(
            "Expected a nonempty numeric matrix matching the fitted forest"
        )
    # Match sklearn's tree input representation before comparing to double thresholds.
    with np.errstate(over="ignore"):
        x = raw.astype(np.float32).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Use finite tree inputs representable in float32")
    columns = list(shared)
    if any(
        isinstance(c, (bool, np.bool_))
        or not isinstance(c, (int, np.integer))
        or c < 0
        or c >= x.shape[1]
        for c in columns
    ):
        raise ValueError("shared must contain valid integer feature indices")
    fixed = np.zeros(x.shape[1], dtype=bool)
    fixed[columns] = True
    ids = np.empty((len(x), len(forest.estimators_)), dtype=np.int64)
    full = grouped = 0
    for start in range(0, len(x), group_size):
        stop = min(start + group_size, len(x))
        if not (x[start:stop, fixed] == x[start, fixed]).all():
            raise ValueError("A shared feature varies within its group")
        for j, model in enumerate(forest.estimators_):
            tree = model.tree_
            stack = [(0, np.arange(start, stop))]
            while stack:
                node, ix = stack.pop()
                left, right = tree.children_left[node], tree.children_right[node]
                if left == -1:
                    ids[ix, j] = node
                    continue
                feature = tree.feature[node]
                threshold = tree.threshold[node]
                full += len(ix)
                if fixed[feature]:
                    grouped += 1
                    stack.append(
                        (left if x[start, feature] <= threshold else right, ix)
                    )
                else:
                    grouped += len(ix)
                    mask = x[ix, feature] <= threshold
                    if mask.any():
                        stack.append((left, ix[mask]))
                    if not mask.all():
                        stack.append((right, ix[~mask]))
    return GroupedLeaves(ids, full, grouped)
