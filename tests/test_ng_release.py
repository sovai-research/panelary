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
