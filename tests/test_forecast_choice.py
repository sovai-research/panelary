"""Causal selection, operational work, and paired rolling-origin comparisons."""

import json
import warnings

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu import ng

pytestmark = pytest.mark.filterwarnings("ignore:PyraForecast:UserWarning")


def test_season_is_fitted_once_on_earliest_prefix():
    x = [0.0, 4.0, 10.0, 3.0] * 24
    result, plan = ng.run(x, task="forecast", policy="adaptive", horizon=3)
    selection = plan["selection"]
    assert plan["input"] == ng.profile(x, task="forecast")
    assert selection["selected"] == "seasonal"
    assert selection["scores"][0]["period"] == 4
    assert selection["scores"][0]["wins"]["seasonal"] == 6
    assert selection["work"]["matched"] == 18
    assert result["mean"].to_list() == [0, 4, 10]
    assert_frame_equal(result, ng.forecast(data=x, policy="adaptive", horizon=3))
    assert_frame_equal(
        result, ng.execute(json.loads(json.dumps(plan, allow_nan=False)), x)
    )
    changed = ng.recommend(
        x[:-18] + list(range(18)), task="forecast", horizon=3, policy="adaptive"
    )
    assert changed["scores"][0]["period"] == 4


def test_native_replay_against_explicit_historical_refits_and_intervals():
    x = np.arange(100.0) + np.random.default_rng(42).standard_normal(100) * 0.3
    result, plan = ng.run(x, task="forecast", horizon=4, policy="adaptive")
    row = plan["selection"]["scores"][0]
    losses = {k: [] for k in ("forecast_a", "last", "drift", "mean")}
    for end in range(76, 100, 4):
        past = x[:end]
        truth = x[end : end + 4]
        losses["forecast_a"].append(
            abs(ng.forecast_a(past, horizon=4)["mean"].to_numpy() - truth)
        )
        losses["last"].append(abs(past[-1] - truth))
        losses["mean"].append(abs(past.mean() - truth))
        losses["drift"].append(
            abs(past[-1] + (past[-1] - past[0]) * np.arange(1, 5) / (end - 1) - truth)
        )
    for k, errs in losses.items():
        assert row["scores"][k] == pytest.approx(np.mean(errs))
    if row["selected"] != "forecast_a":
        np.testing.assert_allclose(
            result["upper"] - result["mean"], np.max(losses[row["selected"]], axis=0)
        )
        np.testing.assert_allclose(
            result["mean"] - result["lower"], result["upper"] - result["mean"]
        )


def test_one_pass_run_binds_validation_records_and_rejects_tampering(monkeypatch):
    from nogpu import pyra

    fit = pyra.forecast
    calls = []

    def counted(*args, **kwargs):
        calls.append(len(args[0]))
        return fit(*args, **kwargs)

    monkeypatch.setattr(pyra, "forecast", counted)
    x = list(range(70))
    _, plan = ng.run(x, task="forecast", horizon=2, policy="adaptive")
    assert calls == list(range(58, 71, 2))
    assert plan["selection"]["work"]["rows"] == sum(calls)
    assert plan["selection"]["work"]["fits"] == len(calls)
    with pytest.raises(ValueError, match="values"):
        ng.execute(plan, [500] + x[1:])
    plan["selection"]["selected"] = "other"
    with pytest.raises(ValueError, match="signature"):
        ng.execute(plan, x)
    assert len(calls) == 7


def test_each_vintage_uses_the_revision_then_available():
    t = np.arange(80)
    df = pl.DataFrame({"time": t, "posted": t, "sales": np.sin(t)})
    late = df[23:24].with_columns(
        pl.lit(78, dtype=pl.Int64).alias("posted"), pl.lit(5.0).alias("sales")
    )
    df = pl.concat([df, late])
    opts = {"horizon": 3, "as_of": 79, "available_at": "posted", "policy": "adaptive"}
    plan = ng.plan(df, task="forecast", **opts)
    row = plan["selection"]["scores"][0]
    losses = []
    for end in range(62, 80, 3):
        prefix = ng.forecast_a(df, as_of=end - 1, available_at="posted", horizon=3)
        losses.extend(abs(prefix["mean"].to_numpy() - np.sin(t[end : end + 3])))
    assert row["scores"]["forecast_a"] == pytest.approx(np.mean(losses))
    twin = df.with_columns(
        pl.when((pl.col("time") == 23) & (pl.col("posted") == 23))
        .then(-600.0)
        .otherwise(pl.col("sales"))
        .alias("sales")
    )
    newer = ng.plan(twin, task="forecast", **opts)
    assert plan["values"] == newer["values"]
    assert plan["selection"]["vintages"] != newer["selection"]["vintages"]
    with pytest.raises(ValueError, match="vintages"):
        ng.execute(plan, twin)


def test_delayed_entire_history_matches_true_timestamp_not_shifted_truth():
    t = np.arange(91)
    x = np.sin(t)
    df = pl.DataFrame({"time": t, "posted": t + 2, "x": x})
    opts = {"horizon": 3, "as_of": 90, "available_at": "posted", "policy": "adaptive"}
    with pytest.warns(UserWarning, match="published"):
        row = ng.recommend(df, task="forecast", **opts)["scores"][0]
    assert row["blocks"] == 6
    expected = [abs(x[i - 1] - x[i : i + 3]) for i in range(69, 87, 3)]
    assert row["scores"]["last"] == pytest.approx(np.mean(expected))
    with pytest.raises(ValueError, match="published"):
        ng.forecast(df, live=True, **opts)


def test_no_change_with_short_history_ties_or_an_irregular_clock():
    for x in [list(range(25)), [1.0] * 40]:
        result, plan = ng.run(x, task="forecast", horizon=2, policy="adaptive")
        assert plan["selection"]["selected"] == "forecast_a"
        assert_frame_equal(result, ng.forecast_a(x, horizon=2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        irregular = pl.DataFrame({"time": np.arange(50) ** 2, "x": np.arange(50)})
        result, plan = ng.run(irregular, task="forecast", policy="adaptive")
        assert plan["selection"]["selected"] == "forecast_a"
        assert plan["selection"]["scores"][0]["reason"] == "incomplete_replay"
        assert_frame_equal(result, ng.forecast_a(irregular))


def test_multichannel_ragged_panel_is_keyed_and_each_origin_is_separate():
    a = pl.DataFrame(
        {
            "id": ["B"] * 64,
            "time": range(64),
            "x": [1.0, 3.0, 5.0, 8.0] * 16,
            "y": np.arange(64.0),
        }
    )
    b = pl.DataFrame(
        {
            "id": ["A"] * 88,
            "time": range(88),
            "x": np.arange(88.0),
            "y": [-0.1, -20.0, 9.0, 10.0] * 22,
        }
    )
    earlier = pl.concat([a, b])
    later = earlier.with_columns(
        pl.when(pl.col("time") >= 64).then(10_000.0).otherwise(pl.col("x")).alias("x")
    )
    opts = {"columns": ["y", "x"], "policy": "adaptive", "horizon": 4}
    output, plan = ng.run(earlier, task="forecast", **opts)
    alt = ng.forecast(later, **opts)
    key = pl.col("id") == "B"
    assert_frame_equal(output.filter(key), alt.filter(key))
    rows = plan["selection"]["scores"]
    assert [(r["column"], r["entity_index"]) for r in rows] == [
        ("y", 0),
        ("y", 1),
        ("x", 0),
        ("x", 1),
    ]
    for i, r in enumerate(rows):
        if r["selected"] == "seasonal":
            x = earlier.filter(pl.col("id") == ["A", "B"][i % 2])[r["column"]]
            assert output["mean"].slice(4 * i, 4).to_list() == x.tail(4).to_list()
    assert any(r["selected"] == "seasonal" for r in rows)


def test_tensor_time_axis_matches_the_same_wide_panel():
    x = np.arange(360.0).reshape(90, 2, 2)
    a = ng.forecast(x, policy="adaptive", time_axis=0, horizon=2, as_of=72)
    b = ng.forecast(x[:73].swapaxes(0, 1), policy="adaptive", horizon=2)
    assert_frame_equal(a, b)


def test_invalid_policies_cannot_repoint_pins():
    x = list(range(50))
    for task in ("forecast", "impute", "predict"):
        assert "adaptive" in ng.models()[task]["policies"]
        with pytest.raises(ValueError, match="Pinned"):
            getattr(ng, task + "_a")(
                x, policy="adaptive", **({"target": "y"} if task == "predict" else {})
            )
    for task in ("cluster", "change", "monitor", "detect", "select", "reduce"):
        assert ng.models()[task]["policies"] == ["fixed"]
        with pytest.raises(ValueError, match="fixed"):
            ng.plan(x, task=task, policy="adaptive")
    with pytest.raises(ValueError, match="policy"):
        ng.forecast(x, policy="third-party")
    with pytest.raises(TypeError):
        ng.forecast(x, policy="adaptive", misspelt=True)
