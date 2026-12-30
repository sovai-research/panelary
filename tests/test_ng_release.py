"""Public entry points, selection and as-of replay across the entire workflow."""

import inspect
import json
from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import nogpu
from nogpu import ng


def test_installed_generations_and_signatures_are_real():
    catalog = ng.models()
    assert set(catalog) == {
        "forecast",
        "impute",
        "predict",
        "change",
        "monitor",
        "cluster",
        "reduce",
        "detect",
        "select",
    }
    for task, row in catalog.items():
        assert row["call"] == f"{task}_a"
        assert callable(getattr(ng, row["call"]))
        assert inspect.signature(getattr(ng, row["call"])) == inspect.signature(
            getattr(ng, task)
        )
        assert not hasattr(ng, task + "_b")
        assert not hasattr(ng, task + "_c")
    catalog["forecast"]["call"] = "other"
    assert ng.models()["forecast"]["call"] == "forecast_a"
    assert ng.inspect([3, 4])["kind"] == "series"


def _sales():
    return pl.DataFrame(
        {
            "id": [name for name in ("A", "B") for _ in range(36)],
            "time": list(range(36)) * 2,
            "release": list(range(36)) * 2,
            "sales": [2.0 + i % 7 for i in range(72)],
        }
    )


def test_future_twins_match_profile_choice_predictions_and_ranges():
    df = _sales()
    options = {"available_at": "release", "as_of": 26, "horizon": 4, "season": 7}
    frozen = df.filter(pl.col("time") <= 26)
    future = df.filter(pl.col("time") > 26).with_columns(pl.lit(1e7).alias("sales"))
    late = df.head(1).with_columns(
        pl.lit(27, dtype=pl.Int64).alias("release"), pl.lit(-1e7).alias("sales")
    )
    new_entity = future.with_columns(
        pl.lit("unseen").alias("id"), pl.lit(None, dtype=pl.Float64).alias("sales")
    )
    twin = pl.concat([frozen, late, future, new_entity])
    decision = ng.plan(df, task="forecast", **options)
    assert decision["versions"]["nogpu"] == nogpu.__version__
    assert decision == ng.plan(twin, task="forecast", **options)
    assert decision == ng.plan(frozen.lazy(), task="forecast", **options)
    assert ng.recommend(df, task="forecast", **options)["call"] == "forecast_a"
    expected = ng.forecast_a(frozen, **options)
    with ng.receipt(show=False) as bill:
        result = ng.execute(json.loads(json.dumps(decision)), twin)
    assert "PyraForecast" in [item.name for item in bill.items]
    assert_frame_equal(expected, result)
    assert_frame_equal(expected, ng.forecast(twin, **options))


def test_early_changes_reject_even_when_summary_is_identical():
    df = _sales()
    plan = ng.plan(df, task="forecast", horizon=2)
    swapped = df.with_columns(pl.col("sales").reverse())
    with pytest.raises(ValueError, match="values"):
        ng.execute(plan, swapped)
    plan["selection"]["call"] = "missing"
    with pytest.raises(ValueError, match="selection.call"):
        ng.execute(plan, df)
    plan = ng.plan(df, task="forecast", horizon=2)
    plan["options"]["horizon"] = 9
    with pytest.raises(ValueError, match="signature"):
        ng.execute(plan, df)


def test_training_plan_does_not_record_unknown_labels():
    df = pl.DataFrame(
        {
            "time": list(range(8)),
            "release": [1, 2, 3, 4, 5, 6, 8, 9],
            "outcome": list(range(8)),
            "x": list(range(8)),
        }
    )
    args = {"task": "select", "as_of": 6, "target": "outcome", "known_at": "release"}
    original = ng.plan(df, **args)
    twin = df.with_columns(
        pl.when(pl.col("release") > 6)
        .then(-999)
        .otherwise(pl.col("outcome"))
        .alias("outcome")
    )
    assert ng.plan(twin, **args) == original
    assert original["input"]["columns"] == ["x"]
    assert original["input"]["rows"] == 6


def test_closed_registry_and_replay_fail_before_fitting():
    for task in ("forecast_c", "exec", "models", "features"):
        with pytest.raises(ValueError):
            ng.plan(_sales(), task=task)
    for task in ("change", "detect"):
        with pytest.raises(ValueError, match="monitor"):
            ng.plan(_sales(), task=task, live=True)
    with pytest.raises(ValueError, match="horizon"):
        ng.plan(_sales(), task="forecast", horizon=0)
    with pytest.raises(TypeError):
        ng.plan(_sales(), task="forecast", misspelt=1)


def test_calendar_plan_roundtrip():
    df = _sales().with_columns(
        pl.Series("time", [date(2026, 1, 1) + timedelta(days=i) for i in range(36)] * 2)
    )
    plan = ng.plan(df, task="forecast", as_of=date(2026, 1, 22), columns=["sales"])
    assert ng.execute(json.loads(json.dumps(plan)), df).height == 2


def test_workflow_rejects_late_or_retrospective_dependencies():
    df = _sales()
    downstream = ng.plan(df, task="forecast", columns="sales", as_of=27)
    for task in ("detect", "change"):
        step = ng.plan(df, task=task, columns="sales", as_of=23)
        with pytest.raises(ValueError, match="Step 1.*monitor"):
            ng.check_workflow(step, downstream)
    live = ng.plan(df, task="monitor", columns="sales", live=True, as_of=26)
    ng.check_workflow(json.loads(json.dumps(live)), downstream)
    late = ng.plan(df, task="monitor", columns="sales", live=True, as_of=29)
    with pytest.raises(ValueError, match="Step 2.*after"):
        ng.check_workflow(late, downstream)
    live["options"]["as_of"] = 12
    with pytest.raises(ValueError, match="Recompile"):
        ng.check_workflow(live, downstream)


def test_trace_roundtrip_and_a_leaky_twin():
    df = _sales()
    ng.audit(
        df, df.filter(pl.col("time") < 27), task="forecast", as_of=24, columns="sales"
    )
    altered = df.with_columns((pl.col("sales") + 8).alias("sales"))
    with pytest.raises(ValueError, match="First difference in input"):
        ng.audit(df, altered, task="forecast", as_of=24, columns="sales")
    a = ng.trace(df, task="forecast", columns="sales", horizon=3)
    b = json.loads(json.dumps(a))
    assert ng.compare(a, b) == {"first": None, "changes": {}}
    b["output"] = "different"
    assert ng.compare(a, b)["first"] == "output"


@pytest.mark.parametrize("task,field", [("monitor", "history"), ("detect", "normal")])
def test_calendar_boundaries_survive_json(task, field):
    start = date(2026, 1, 1)
    df = pl.DataFrame(
        {
            "day": [start + timedelta(days=i) for i in range(120)],
            "value": [float(i % 7) for i in range(120)],
        }
    )
    options = {field: date(2026, 2, 25), "time": "day"}
    expected = getattr(ng, task)(df, **options)
    plan = ng.plan(df, task=task, **options)
    saved = json.loads(json.dumps(plan))
    assert saved["options"][field] == "2026-02-25"
    assert_frame_equal(expected, ng.execute(saved, df))


def test_query_is_bound_separately_for_prediction():
    table = {"x": [1.0, 2.0, 3.0, 55.0], "y": [1, 1, 2, None]}
    decision = ng.plan(table, task="predict", target="y", model_task="regression")
    changed = ng.plan(
        {**table, "x": [1.0, 2.0, 3.0, 100.0]},
        task="predict",
        target="y",
        model_task="regression",
    )
    assert decision["values"] == changed["values"]
    assert decision["training"] == changed["training"]
    assert decision["query"] != changed["query"]
    with pytest.raises(ValueError, match="query"):
        ng.execute(decision, {**table, "x": [1.0, 2.0, 3.0, 100.0]})


def test_explicit_regression_plan():
    pytest.importorskip("catboost")
    data = {"x": list(range(20)), "y": [i * 2.0 for i in range(19)] + [None]}
    decision = ng.plan(data, task="predict", target="y", model_task="regression")
    expected = ng.predict_a(data, target="y", task="regression")
    assert_frame_equal(ng.execute(decision, data), expected)


def test_plan_binds_revisions_used_only_at_earlier_origins():
    df = _sales().filter((pl.col("id") == "B") | (pl.col("time") <= 25))
    old_row = (pl.col("id") == "B") & (pl.col("time") == 22)
    update = df.filter(old_row).with_columns(release=pl.lit(35, pl.Int64), sales=65.0)
    both = pl.concat([df, update])
    changed = pl.concat(
        [df.with_columns(sales=pl.when(old_row).then(-3.0).otherwise("sales")), update]
    )
    day = ng.plan(
        both, task="forecast", available_at="release", as_of=35, columns="sales"
    )
    revised = ng.plan(
        changed, task="forecast", available_at="release", as_of=35, columns="sales"
    )
    assert day["values"] == revised["values"]
    assert day["origins"] != revised["origins"]
    with pytest.raises(ValueError, match="origins"):
        ng.execute(day, changed)


def test_adaptive_twins_bind_profiles_trials_outputs_and_exclude_future_columns():
    early = [
        {"id": "a", "time": t, "posted": t, "x": float((t**2) % 5)} for t in range(84)
    ]
    later = [
        {"id": "b", "time": 85, "posted": 85, "x": "poison", "unknown": 1},
        {"id": "a", "time": 3, "posted": 86, "x": 1000.0},
    ]
    opts = {
        "task": "forecast",
        "policy": "adaptive",
        "available_at": "posted",
        "as_of": 83,
        "horizon": 3,
    }
    with pytest.warns(UserWarning, match="single entity"):
        ng.audit(early, early + later, **opts)
    plan = ng.plan(early, **opts)
    assert plan["selection"]["work"]["matched"] == 18
    assert plan["input"]["columns"] == ["x"]
    assert (
        ng.recommend(early + later, **opts)["selected"] == plan["selection"]["selected"]
    )


def test_supervised_raw_target_type_cannot_change_before_release():
    data = {
        "time": list(range(25)),
        "known_at": list(range(3, 28)),
        "x": list(range(25)),
        "y": list(range(25)),
    }
    hidden = dict(data, y=[*range(21), "a", "b", "c", "d"])
    opts = {"task": "predict", "as_of": 23, "target": "y"}
    for table in (True, False):

        def make(d):
            return (
                d
                if table
                else [
                    dict(zip(d, row, strict=True))
                    for row in zip(*d.values(), strict=True)
                ]
            )

        assert ng.plan(make(data), **opts) == ng.plan(make(hidden), **opts)
        assert ng.profile(make(data), **opts) == ng.profile(make(hidden), **opts)
        assert ng.plan(make(data), **opts)["input"]["rows"] == 21


def test_adaptive_gap_policy_cannot_reuse_late_corrections():
    early = [
        {"time": i, "posted": i, "x": i % 12 if i != 112 else None} for i in range(128)
    ]
    changed = early + [{"time": 10, "posted": 110, "x": 100.0}]
    opts = {
        "task": "impute",
        "policy": "adaptive",
        "available_at": "posted",
        "as_of": 125,
        "warmup": 64,
        "live": True,
    }
    a, first = ng.run(early, **opts)
    b, second = ng.run(changed, **opts)
    assert first == second
    assert_frame_equal(a, b)
    assert_frame_equal(a, ng.execute(json.loads(json.dumps(first)), early))
    assert_frame_equal(
        a, ng.impute(changed, **{k: v for k, v in opts.items() if k != "task"})
    )
    assert first["selection"]["work"]["fits"] == 1


def test_workflow_preserves_fractional_nanoseconds():
    times = pl.Series("time", list(range(20))).cast(pl.Datetime("ns"))
    data = pl.DataFrame({"time": times, "value": list(range(20))})
    first = ng.plan(
        data, task="monitor", live=True, as_of="1970-01-01T00:00:00.000000018"
    )
    last = ng.plan(data, task="forecast", as_of="1970-01-01T00:00:00.000000017")
    with pytest.raises(ValueError, match="after"):
        ng.check_workflow(first, last)


def test_query_cannot_choose_training_features_or_change_numeric_schema():
    labelled = [{"x": n, "y": n % 2} for n in range(60)]
    opts = {"task": "predict", "target": "y"}
    first = ng.plan(labelled + [{"x": 3, "y": None}], **opts)
    second = ng.plan(labelled + [{"x": "4", "y": None, "future": 99}], **opts)
    assert first["query"] != second["query"]
    for field in ("input", "values", "training"):
        assert first[field] == second[field]


def test_adaptive_prediction_hidden_label_types_and_fresh_execution():
    pytest.importorskip("catboost")
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    data = {
        "x": list(range(70)),
        "time": list(range(70)),
        "known_at": list(range(2, 72)),
        "y": [2.5 * i for i in range(70)],
    }
    twin = {**data, "y": [*data["y"][:64], *(["future"] * 6)]}
    opts = {
        "task": "predict",
        "as_of": 65,
        "target": "y",
        "policy": "adaptive",
        "model_task": "regression",
        "iterations": 3,
    }
    result, decision = ng.run(data, **opts)
    assert decision["selection"]["work"]["blocks"] == 3
    assert decision["input"]["rows"] == 64
    assert_frame_equal(ng.execute(json.loads(json.dumps(decision)), twin), result)
    assert_frame_equal(
        ng.predict(twin, **{k: v for k, v in opts.items() if k != "task"}), result
    )
