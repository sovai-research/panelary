"""NoGPU's table adapters must reproduce the engines on only the eligible rows."""

from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu import _tabular as ng
from panelary import pyra


def _panel() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    step = np.tile(np.arange(24), 6)
    x = rng.normal(size=step.size)
    return pl.DataFrame(
        {
            "id": np.repeat(np.arange(6), 24),
            "time": step,
            "x": x,
            "noise": rng.normal(size=step.size),
            "y": 2.2 * x,
            "released": step + 3,
            "ready": step,
        }
    )


def test_matrix_and_mixed_table_use_measurements_in_input_order():
    pytest.importorskip("scipy")
    x = np.random.default_rng(43).normal(size=(50, 4))
    table = pl.DataFrame(x).with_columns(group=pl.lit("west"))
    expected = pyra.PyraCluster(3).fit_predict(x)
    for data in (x, table):
        out = ng.cluster_a(data, n_clusters=3)
        np.testing.assert_array_equal(out["entity"], np.arange(len(x)))
        np.testing.assert_array_equal(out["cluster"], expected)
    xy = ng.reduce_a(x)
    np.testing.assert_array_equal(
        xy.select("map_0", "map_1").to_numpy(), pyra.PyraMap().fit_transform(x)
    )
    with pytest.raises(ValueError, match="numeric"):
        ng.cluster_a(table, columns="group")


def test_panel_snapshots_exclude_later_rows_and_revisions():
    pytest.importorskip("scipy")
    data = _panel()
    prefix = data.filter(pl.col("time") <= 12)
    revised = prefix.with_columns(x=pl.col("x") * -1, ready=pl.lit(30, dtype=pl.Int64))
    changed = pl.concat([data, revised])
    args = {"as_of": 12, "available_at": "ready", "columns": ["x", "noise"]}
    expected = pyra.cluster(
        prefix, columns=args["columns"], entity="id", time="time", n_clusters=2
    )
    assert_frame_equal(ng.cluster_a(changed, n_clusters=2, **args), expected)
    expected = pyra.map(prefix, columns=args["columns"], entity="id", time="time")
    assert_frame_equal(ng.reduce_a(changed, **args), expected)


def test_panel_snapshot_compares_features_without_a_time_history():
    pytest.importorskip("scipy")
    snapshot = _panel().filter(pl.col("time") == 7).select("id", "time", "x", "noise")
    expected = pyra.cluster(
        snapshot, by="latest", n_clusters=2, entity="id", time="time"
    )
    assert_frame_equal(ng.cluster_a(snapshot, n_clusters=2), expected)


def test_features_require_identifying_delayed_labels():
    with pytest.raises(ValueError, match="target"):
        ng.features(_panel(), known_at="released")
    # An explicit list of independent measurements is also sufficient.
    out = ng.features(_panel(), columns="x", known_at="released", lags=1)
    assert out.columns == ["id", "time", "x__lag_0"]


def test_map_complete_histories_and_cluster_tensor():
    pytest.importorskip("scipy")
    history = _panel().select("id", "time", "x")
    x = history["x"].to_numpy().reshape(6, 24)
    expected = pyra.PyraMap().fit_transform(x)
    xy = ng.reduce_a(history.reverse())
    np.testing.assert_array_equal(xy.select("map_0", "map_1").to_numpy(), expected)
    assert_frame_equal(ng.reduce_a(x, kind="panel").rename({"entity": "id"}), xy)
    groups = ng.cluster_a(x[:, :, None], n_clusters=2)
    assert_frame_equal(
        groups.rename({"entity": "id"}), ng.cluster_a(history, n_clusters=2)
    )
    with pytest.raises(ValueError, match="same dates"):
        ng.reduce_a(history.slice(1))


def test_trailing_features_use_only_this_entity_and_releases_known_then():
    data = _panel()
    # A correction to an old row was known by the cutoff but arrived after the row.
    correction = data.head(1).with_columns(x=pl.lit(-999.0), ready=pl.col("ready") + 1)
    args = {
        "target": "y",
        "known_at": "released",
        "available_at": "ready",
        "lags": 2,
        "keep_features": True,
    }
    features = ng.features(pl.concat([data, correction]).reverse(), as_of=15, **args)
    assert {"y", "released", "ready"}.isdisjoint(features.columns)
    assert_frame_equal(
        features.sort("id", "time"),
        ng.features(data.filter(pl.col("time") <= 15), **args),
    )
    got = features.sort("id", "time")
    assert got.filter(pl.col("time") == 0)["x__lag_1"].is_nan().all()
    np.testing.assert_array_equal(
        got.filter(pl.col("time") == 1)["x__lag_1"],
        data.filter(pl.col("time") == 0)["x"],
    )


def test_unordered_features_never_create_cross_row_lags():
    table = {"x": [2, 3, 9], "y": [0, 1, 1], "name": ["a", "b", "c"]}
    assert ng.features(table, target="y").columns == ["entity", "x"]
    with pytest.raises(ValueError, match="ordered"):
        ng.features(table, method="delay")
    assert ng.features([1, 2, 3], lags=2)["value__lag_1"].to_list()[1:] == [1, 2]


def test_select_uses_only_training_labels_and_excludes_clocks():
    data = _panel()
    # Most of the visible observations have a pending label that would choose noise.
    late = pl.col("time") > 4
    poisoned = data.with_columns(
        released=pl.when(late).then(100).otherwise(pl.col("released")),
        y=pl.when(late).then(1e5 * pl.col("noise")).otherwise(pl.col("y")),
    )
    args = {
        "target": "y",
        "known_at": "released",
        "available_at": "ready",
        "k": 1,
        "as_of": 18,
    }
    assert ng.select_a(poisoned, **args) == ["x"]
    assert ng.select_a(poisoned.filter(~late), **args) == ["x"]
    assert ng.select_a(
        {"x": [0, 0, 1, 1], "y": ["no", "no", "yes", "yes"]}, target="y"
    ) == ["x"]


@pytest.mark.parametrize("operation", [ng.predict_a, ng.select_a])
def test_target_and_clock_guards(operation):
    data = _panel()
    with pytest.raises(ValueError, match="known_at"):
        operation(data, target="y", as_of=15)
    with pytest.raises(ValueError, match="as_of"):
        operation(data, target="y", known_at="released")
    with pytest.raises(ValueError, match="after"):
        operation(
            data.with_columns(released=pl.col("time")),
            target="y",
            known_at="released",
            as_of=15,
        )
    with pytest.raises(ValueError, match="target"):
        operation(data, target="y", known_at="released", as_of=15, columns=["x", "y"])
    with pytest.raises(ValueError, match="keys"):
        operation(
            data, target="y", known_at="released", as_of=15, columns=["x", "released"]
        )


def test_prediction_requires_out_of_sample_rows_and_correct_cutoff():
    with pytest.raises(ValueError, match="new_data"):
        ng.predict_a({"x": [1, 2, 3], "y": [2, 4, 6]}, target="y")
    data = _panel()
    for day in (14, 16):
        with pytest.raises(ValueError, match="exactly at as_of"):
            ng.predict_a(
                data,
                target="y",
                as_of=15,
                known_at="released",
                new_data=data.filter(pl.col("time") == day),
            )


def test_prediction_explains_the_optional_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", None)
    with pytest.raises(ImportError, match=r"nogpu\[pyraboost\]"):
        ng.predict_a(
            {"x": list(range(16)), "y": list(range(16))},
            target="y",
            new_data={"x": [16]},
            iterations=2,
        )


@pytest.fixture
def boost():
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("catboost")
    return {"iterations": 4, "task": "regression"}


def test_prediction_uses_mixed_features_and_preserves_unlabelled_row_ids(boost):
    rng = np.random.default_rng(123)
    x = rng.normal(size=48)
    data = pl.DataFrame({"x": x, "category": ["A", "B"] * 24, "y": 2.2 * x})
    test_rows = [4, 26]
    marked = (
        data.with_row_index()
        .with_columns(
            y=pl.when(pl.col("index") == 4)
            .then(None)
            .when(pl.col("index") == 26)
            .then(float("nan"))
            .otherwise(pl.col("y"))
        )
        .drop("index")
    )
    out = ng.predict_a(marked, target="y", **boost)
    assert out["entity"].to_list() == test_rows
    train, query = (
        data.filter(~pl.int_range(pl.len()).is_in(test_rows)),
        data[test_rows],
    )
    expected = (
        pyra.PyraBoost(**boost)
        .fit(train.drop("y"), train["y"])
        .predict(query.drop("y"))
    )
    np.testing.assert_allclose(out["prediction"], expected)
    explicit = ng.predict_a(
        train, target="y", new_data=query.with_columns(y=pl.lit(-1000.0)), **boost
    )
    np.testing.assert_allclose(explicit["prediction"], expected)


def test_panel_predictions_equal_frozen_model_with_late_labels_omitted(boost):
    data = _panel().rename({"released": "known_at", "ready": "available_at"})
    args = dict(target="y", as_of=15, known_at="known_at", **boost)
    expected = ng.predict_a(data, **args)
    assert expected.columns == ["id", "time", "prediction"]
    assert expected["time"].to_list() == [15] * 6
    changed = data.with_columns(
        y=pl.when(pl.col("known_at") > 15).then(-1e6).otherwise(pl.col("y")),
        x=pl.when(pl.col("time") > 15).then(1e6).otherwise(pl.col("x")),
    )
    assert_frame_equal(ng.predict_a(changed, **args), expected)
    train = data.filter(pl.col("known_at") <= 15)
    query = data.filter(pl.col("time") == 15).drop("known_at", "y")
    assert_frame_equal(ng.predict_a(train, new_data=query, **args), expected)


def test_calendar_series_releases_and_explicit_query(boost):
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(21)]
    data = pl.DataFrame(
        {
            "date": days[:20],
            "known": [d.isoformat() for d in days[1:]],
            "x": np.arange(20),
            "y": np.arange(20) * 0.8,
        }
    )
    out = ng.predict_a(
        data,
        target="y",
        known_at="known",
        as_of=days[-1].isoformat(),
        new_data={"date": [days[-1]], "x": [20]},
        **boost,
    )
    assert out.columns == ["date", "prediction"]
    assert out.item(0, "date") == days[-1]
    assert np.isfinite(out.item(0, "prediction"))


def test_predict_class_labels_for_an_explicit_new_table(boost):
    x = np.tile(np.arange(10), 4)
    table = pl.DataFrame({"x": x, "y": np.where(x >= 5, "high", "low")})
    out = ng.predict_a(
        table, target="y", new_data={"x": [8, 3]}, iterations=boost["iterations"]
    )
    assert out.height == 2
    assert set(out["prediction"].to_list()) <= {"low", "high"}
