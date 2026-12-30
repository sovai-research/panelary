"""Visibility tests with independently rebuilt vintages and grouped execution."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu import ng

OPTIONS = {
    "entity": "id",
    "time": "day",
    "column": "v",
    "available_at": "posted",
    "window": 2,
}


def test_each_decision_has_its_own_vintage():
    q = pl.DataFrame(
        {"id": ["b", "a", "a", "a", "a", "a", "a"], "day": [8, 5, 3, 2, 4, 6, 7]}
    )
    events = pl.DataFrame(
        {
            "id": ["a"] * 6 + ["b"],
            "day": [1, 1, 2, 3, 3, 9, 3],
            "posted": [1, 4, 4, 3, 6, 1, 3],
            "v": [2, 22, 3, 4, None, 900, 5],
        }
    )
    actual = ng.history_features(q, events, **OPTIONS)
    assert actual["v_count"].to_list() == [1, 2, 1, 1, 2, 2, 1]
    assert actual["v_last"].to_list() == [5, 4, 2, 2, 4, 4, 3]
    assert actual["v_mean"].to_list() == [5, 3.5, 2, 2, 3, 3.5, 3]
    assert_frame_equal(actual.select("id", "day"), q)
    for i, row in enumerate(q.iter_rows(named=True)):
        known = events.filter(
            (pl.col("id") == row["id"])
            & (pl.col("day") < row["day"])
            & (pl.col("posted") < row["day"])
        )
        assert_frame_equal(
            ng.history_features(q.slice(i, 1), known.reverse(), **OPTIONS),
            actual.slice(i, 1),
        )
    future = pl.DataFrame(
        {"id": ["a", "a"], "day": [1, 100], "posted": [10, 1], "v": [99999, -99999]}
    )
    assert_frame_equal(
        ng.history_features(q, pl.concat([future, events]), **OPTIONS), actual
    )


def test_a_late_correction_is_applied_only_when_it_is_past():
    ns = 1_728_000_000_000_000_000

    def stamp(offsets):
        return pl.Series([ns + i for i in offsets]).cast(pl.Datetime("ns"))

    events = pl.DataFrame(
        {"id": [1, 1], "day": stamp([0, 0]), "posted": stamp([1, 3]), "v": [1.0, 200.0]}
    )
    q = pl.DataFrame({"id": [1] * 4, "day": stamp([1, 2, 3, 4])})
    assert ng.history_features(q, events, **OPTIONS)["v_last"].to_list() == [
        None,
        1.0,
        1.0,
        200.0,
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        ng.history_features(q, pl.concat([events, events]), **OPTIONS)
    with pytest.raises(ValueError, match="clock"):
        ng.history_features(
            q, events.with_columns(pl.col("posted").cast(pl.Datetime("ms"))), **OPTIONS
        )
    with pytest.raises(ValueError, match="window"):
        ng.history_features(q, events, **{**OPTIONS, "window": 0})


def test_histories_match_independent_cutoffs():
    rng = np.random.default_rng(831)
    events = pl.DataFrame(
        {
            "id": np.repeat([1, 2, 3], 36),
            "day": np.tile(np.repeat(np.arange(18), 2), 3),
            "v": rng.normal(size=108),
        }
    ).with_columns(
        posted=pl.col("day")
        + pl.Series(np.tile([0, 4], 54))
        + pl.Series(rng.integers(0, 3, 108))
    )
    q = pl.DataFrame({"id": rng.integers(1, 5, 100), "day": rng.integers(0, 22, 100)})
    out = ng.history_features(q, events, **OPTIONS)
    for (entity, t), row in zip(q.iter_rows(), out.iter_rows(named=True), strict=True):
        latest = {}
        for k, event, x, posted in sorted(events.iter_rows(), key=lambda rec: rec[3]):
            if k == entity and max(event, posted) < t:
                latest[event] = x
        visible = [latest[k] for k in sorted(latest)[-2:]]
        assert row["v_count"] == len(visible)
        if visible:
            assert row["v_mean"] == pytest.approx(np.mean(visible))
            assert row["v_last"] == visible[-1]
        else:
            assert row["v_mean"] is None and row["v_last"] is None


@pytest.mark.parametrize("classification", [True, False])
def test_grouped_paths_and_mutated_future(classification):
    ensemble = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(17)
    X = rng.normal(size=(128, 4))
    y = X[:, 0] + 0.3 * X[:, 3]
    cls = (
        ensemble.RandomForestClassifier
        if classification
        else ensemble.ExtraTreesRegressor
    )
    forest = cls(n_estimators=7, random_state=15, max_depth=6).fit(
        X, y > 0 if classification else y
    )
    q = rng.normal(size=(27, 4))
    q[:, :2] = np.repeat(rng.normal(size=(6, 2)), 5, axis=0)[: len(q)]
    args = {"forest": forest, "group_size": 5, "shared": [0, 1]}
    got = ng.grouped_leaves(q, **args)
    np.testing.assert_array_equal(got.leaves, forest.apply(q))
    assert got.comparisons == forest.decision_path(q)[0].nnz - got.leaves.size
    assert got.grouped_comparisons < got.comparisons
    control = ng.grouped_leaves(q, forest=forest, group_size=4, shared=[])
    assert control.grouped_comparisons == control.comparisons
    q[10:] *= 10
    np.testing.assert_array_equal(
        ng.grouped_leaves(q, **args).leaves[:10], got.leaves[:10]
    )
    q[1, 0] += 1
    with pytest.raises(ValueError, match="varies"):
        ng.grouped_leaves(q, **args)
    q[1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        ng.grouped_leaves(q, **args)
