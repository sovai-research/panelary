"""Input shape, row identity and point-in-time guarantees of the public resolver."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import polars as pl
import pytest

from nogpu._inputs import describe, inspect, prepare
from nogpu.core.panel_frame import PanelFrame


@pytest.mark.parametrize(
    "values", [[1, 2, None], np.array([1.0, 2.0, np.nan]), pl.Series([1, 2, None])]
)
def test_vector_is_an_ordered_single_series(values):
    p = prepare(values, task="forecast")
    assert p.kind == "series" and p.columns == ["value"]
    assert p.synthetic_entity and p.synthetic_time
    assert p.frame[p.entity].to_list() == [0, 0, 0]
    assert p.frame[p.time].to_list() == [0, 1, 2]
    assert inspect(values)["profile"]["value"]["missing"] == 1


def test_preserves_series_name_even_if_it_is_a_reserved_key():
    p = prepare(pl.Series("step", [9, 8]), task="monitor")
    assert p.columns == ["step"] and p.time != "step"
    assert p.frame["step"].to_list() == [9, 8]


def test_matrix_has_two_interpretations_and_explicit_time_axis():
    values = np.arange(6).reshape(3, 2)
    ordered = prepare(values, task="forecast")
    assert ordered.columns == ["value_0", "value_1"]
    assert ordered.frame[ordered.entity].to_list() == [0, 0, 0]
    assert ordered.frame[ordered.time].to_list() == [0, 1, 2]
    samples = prepare(values.tolist(), task="cluster")
    assert samples.kind == "matrix"
    assert samples.frame[samples.entity].to_list() == [0, 1, 2]
    assert samples.frame[samples.time].to_list() == [0, 0, 0]
    transposed = prepare(values.T, task="features", time_axis=-1)
    assert transposed.kind == "series"
    assert transposed.frame.equals(ordered.frame)


def test_panel_matrix_and_tensor_preserve_groups_and_cut_within_each_group():
    values = np.arange(24).reshape(2, 3, 4)
    p = prepare(values, task="forecast", as_of=1)
    assert p.kind == "tensor" and not p.synthetic_entity and p.synthetic_time
    assert p.frame[p.entity].to_list() == [0, 0, 1, 1]
    assert p.frame[p.time].to_list() == [0, 1, 0, 1]
    assert p.frame["value_3"].to_list() == [3, 7, 15, 19]
    other = prepare(values.swapaxes(0, 1), task="forecast", time_axis=0, as_of=1)
    assert other.frame.equals(p.frame)
    matrix = prepare(
        values[:, :, 3].T, task="forecast", kind="panel", time_axis=0, as_of=1
    )
    assert matrix.kind == "panel" and matrix.columns == ["value"]
    assert matrix.frame["value"].equals(p.frame["value_3"])


def test_table_keeps_row_order_original_names_and_mixed_types():
    df = pl.DataFrame(
        {"id": [9, 4], "z": [2.0, 1.0], "colour": ["red", "blue"], "ok": [False, True]}
    )
    p = prepare(df.lazy(), task="predict")
    assert p.kind == "table" and p.synthetic_entity and p.synthetic_time
    assert p.columns == ["z", "colour", "ok"]
    assert p.frame.select(df.columns).equals(df)
    assert p.frame[p.entity].to_list() == [0, 1]
    assert p.frame[p.time].to_list() == [0, 0]
    assert prepare(df, task="reduce", columns=["ok", "z"]).columns == ["ok", "z"]


def test_time_key_detection_and_temporal_sorting():
    events = [
        {"observation": date(2025, 2, 2), "reading": 2},
        {"observation": date(2025, 2, 1), "reading": 1},
    ]
    p = prepare(events, task="detect")
    assert p.kind == "series" and p.time == "observation" and p.synthetic_entity
    assert p.frame["reading"].to_list() == [1, 2]
    df = pl.DataFrame(
        {"unique_id": ["b", "a", "b"], "ds": [2, 1, 1], "y": [22, 11, 21]}
    )
    assert prepare(df, task="forecast").frame["y"].to_list() == [11, 21, 22]
    assert prepare(df, task="predict").frame["y"].to_list() == [22, 11, 21]


def test_panel_frame_keys_are_authoritative():
    frame = pl.DataFrame({"shop": [5, 5], "week": [2, 1], "demand": [20, 10]})
    panel = PanelFrame(frame, entity="shop", time="week")
    p = prepare(panel, task="impute")
    assert (p.entity, p.time, p.kind) == ("shop", "week", "panel")
    assert p.frame["demand"].to_list() == [10, 20]
    with pytest.raises(ValueError, match="conflict"):
        prepare(panel, task="forecast", time="demand")


def test_pandas_series_index_and_nullable_data_without_pyarrow():
    pd = pytest.importorskip("pandas")
    series = pd.Series(
        [4, 1], name="demand", index=pd.to_datetime(["2025-01-03", "2025-01-01"])
    )
    p = prepare(series, task="forecast", as_of="2025-01-02")
    assert p.columns == ["demand"] and p.frame["demand"].to_list() == [1]
    frame = pd.DataFrame(
        {"id": ["a", "b"], "time": [1, 2], "x": pd.array([1, None], dtype="Int64")}
    )
    assert inspect(frame)["profile"]["x"]["missing"] == 1


def test_known_revision_and_event_cutoffs_before_key_validation_or_profiling():
    before = pl.DataFrame(
        {
            "id": ["a", "a", "b"],
            "time": [1, 2, 1],
            "published": [1, 3, 1],
            "x": [10, 20, 90],
        }
    )
    later = pl.DataFrame(
        {
            "id": ["a", "a", "a", "c", "d"],
            "time": [1, 2, 2, 4, 1],
            "published": [4, 4, 4, 2, 11],
            "x": [11, 200, 2000, 1000, -200],
        }
    )
    opts = {"as_of": 3, "available_at": "published"}
    report = inspect(before, **opts)
    assert report == describe(pl.concat([later, before]).lazy(), **opts)
    assert report["entities"] == 2 and report["rows"] == 3
    assert report["min_length"] == 1 and report["max_length"] == 2
    assert report["columns"] == ["x"] and report["profile"]["x"]["mean"] == 40
    assert "published" not in report["dtypes"]
    revisions = pl.concat([later.head(1), before])
    assert prepare(revisions, task="forecast", as_of=4, available_at="published").frame[
        "x"
    ].to_list() == [11, 20, 90]
    with pytest.raises(ValueError, match="Duplicate"):
        inspect(pl.concat([later, before]), as_of=4, available_at="published")


def test_supervised_decision_limits_and_outcome_exclusion():
    frame = pl.DataFrame(
        {
            "time": [1, 2, 1, 3],
            "visible": [1, 2, 2, 4],
            "settled": [2, 4, 5, 6],
            "feature": [2, 4, 100, 1000],
            "outcome": [40, 50, 5, 0],
        }
    )
    kwargs = {
        "task": "predict",
        "available_at": "visible",
        "known_at": "settled",
        "as_of": 4,
    }
    prepared = prepare(frame, **kwargs)
    assert prepared.frame["feature"].to_list() == [2, 4]
    assert prepared.frame["settled"].to_list() == [2, 4]
    report = inspect(frame, target="outcome", **kwargs)
    assert report["columns"] == ["feature"]
    assert report["profile"]["feature"]["mean"] == 3
    assert report == inspect(
        frame.with_columns(pl.lit(-1).alias("outcome")), target="outcome", **kwargs
    )


def test_iso_timestamps_use_instant_order_and_inclusive_cutoff():
    values = {
        "date": ["2025-05-02T00:30:00+01:00", "2025-05-02T00:00:01Z"],
        "x": [1, 2],
    }
    p = prepare(
        values, task="forecast", as_of=datetime(2025, 5, 2, tzinfo=timezone.utc)
    )
    assert p.frame["x"].to_list() == [1]
    with pytest.raises(ValueError, match="zone"):
        inspect(values, as_of="2025-05-02")


def test_profile_is_json_safe_and_cannot_infer_types_from_future_values():
    assert inspect([3, 4], as_of=1) == inspect([3, 4, "future"], as_of=1)
    report = inspect(pl.Series("x", [None, 1.0, np.inf, np.nan]))
    assert report["profile"]["x"]["missing"] == 3
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_ambiguous_keys_require_explicit_overrides():
    df = pl.DataFrame(
        {"id": [1], "ticker": ["one"], "time": [0], "date": [3], "x": [9]}
    )
    with pytest.raises(ValueError, match="Ambiguous time"):
        inspect(df)
    with pytest.raises(ValueError, match="Ambiguous entity"):
        inspect(df, time="date")
    assert inspect(df, entity="ticker", time="time", columns="x")["columns"] == ["x"]


@pytest.mark.parametrize(
    ("values", "options", "message"),
    [
        ([], {}, "nonempty"),
        ([[1], [2, 3]], {}, "rectangular"),
        (np.zeros((1, 1, 1, 1)), {}, "3-D"),
        ([1, 2], {"time_axis": 1}, "time_axis"),
        ([1, 2], {"as_of": -1}, "visible"),
        ([1, 2], {"as_of": float("nan")}, "finite"),
        ({"x": [1]}, {"as_of": 1}, "time="),
        ({"time": [1, 1], "x": [1, 2]}, {}, "Duplicate"),
        ({"time": [1, None], "x": [1, 2]}, {}, "Missing"),
        ({"time": [1], "x": [7]}, {"columns": "time"}, "distinct"),
        ({"time": [1], "x": [7]}, {"entity": "time"}, "distinct"),
        ({"ts": [1], "x": [7]}, {"time": "missing"}, "Unknown time"),
        ({"time": [1], "available_at": [1], "x": [2]}, {}, "as_of"),
    ],
)
def test_invalid_or_ambiguous_inputs_fail_closed(values, options, message):
    with pytest.raises(ValueError, match=message):
        inspect(values, **options)


def test_profile_uses_only_released_training_labels_while_prepare_retains_queries():
    frame = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "time": [1, 2, 3],
            "settled": [2, 4, None],
            "feature": [1, 90, 900],
            "outcome": [200, 40, 50],
        }
    )
    config = {"task": "predict", "as_of": 3, "known_at": "settled"}
    assert prepare(frame, **config).frame.height == 3
    report = inspect(frame, target="outcome", **config)
    assert report == inspect(frame.head(1), target="outcome", **config)
    assert report["columns"] == ["feature"]
    assert report["profile"]["feature"]["mean"] == 1
    with pytest.raises(ValueError, match="No labels"):
        inspect(frame.tail(2), target="outcome", **config)


@pytest.mark.parametrize("future", [1.5, "not measured", {"future": "only"}])
def test_raw_column_types_are_inferred_at_the_forecast_origin(future):
    from nogpu import ng

    before = {"time": list(range(30)), "sales": list(range(30))}
    after = {"time": list(range(31)), "sales": [*range(30), future]}
    with pytest.warns(UserWarning, match="single entity"):
        ng.audit(before, after, task="forecast", as_of=24, horizon=3)


def test_record_keys_and_superseded_revisions_cannot_change_the_visible_schema():
    visible = [
        {"time": 1, "posted": 1, "x": 3},
        {"time": 2, "posted": 3, "x": 4},
    ]
    altered = [
        {"time": 4, "posted": 4, "x": "later", "timestamp": 12, "extra": 1.5},
        visible[0],
        {"time": 2, "posted": 2, "x": "stale", "retired": 12},
        visible[1],
        {"time": 1, "posted": 9, "x": 2.5, "id": "new"},
    ]
    options = {"task": "forecast", "available_at": "posted", "as_of": 3}
    assert inspect(visible, **options) == inspect(altered, **options)
    assert prepare(visible, **options).frame.equals(prepare(altered, **options).frame)


@pytest.mark.parametrize("task", ["predict", "select"])
@pytest.mark.parametrize("table", [True, False])
def test_training_summary_matches_labelled_rows_and_prepare_keeps_queries(task, table):
    raw = {
        "x": [1.0, 2.0, 3.0, 999999.0, 1000000.0],
        "y": [1.0, 1.0, 2.0, None, np.nan],
    }
    options = {"task": task}
    if not table:
        raw.update(time=[1, 2, 3, 4, 5], released=[2, 3, 4, 5, 6])
        options.update(known_at="released", as_of=6)
    for data in (raw, pl.DataFrame(raw), pl.DataFrame(raw).to_dicts()):
        assert prepare(data, **options).frame.height == 5
        report = inspect(data, target="y", **options)
        assert report["rows"] == 3
        assert report["profile"]["x"]["mean"] == 2.0


def test_raw_query_features_cannot_change_training_types_or_columns():
    records = [{"x": 1, "y": 1}, {"x": 2, "y": 0}]
    queries = [{"x": "unlabelled", "unknown": 42, "y": None}]
    options = {"task": "predict", "target": "y"}
    assert inspect(records, **options) == inspect(records + queries, **options)


def test_dated_profile_respects_training_decision_and_publication_times():
    frame = pl.DataFrame(
        {
            "time": [1, 2, 3],
            "posted": [2, 4, 3],
            "x": [1, 100, 200],
            "y": [1, 2, 3],
        }
    )
    report = inspect(frame, task="select", target="y", known_at="posted", as_of=3)
    assert report["rows"] == 1
    assert report["profile"]["x"]["mean"] == 1


def test_replaying_a_timestamp_preserves_nanoseconds_and_checks_singleton_origins():
    ticks = pl.Series("time", [1, 2, 3]).cast(pl.Datetime("ns"))
    frame = pl.DataFrame({"time": ticks, "x": [1, 2, 3]})
    snapshot = prepare(frame, task="forecast", as_of=ticks.slice(1, 1))
    assert snapshot.frame["x"].to_list() == [1, 2]
    with pytest.raises(ValueError, match="one non-null"):
        prepare(frame, task="forecast", as_of=ticks)


def test_future_records_cannot_remove_a_panel_key_or_change_its_role():
    rows = [
        {"id": "a", "time": 1, "published_at": 1, "x": 1},
        {"id": "b", "time": 1, "published_at": 1, "x": 2},
    ]
    later = [{"time": 99, "x": "unknown", "ticker": 7}]
    delayed = [{"time": 1, "published_at": 99, "x": 0}]
    options = {"task": "forecast", "as_of": 5}
    assert inspect(later + rows, **options) == inspect(rows, **options)
    assert inspect(rows + delayed, **options) == inspect(rows, **options)
