"""Check generation A against Pyra itself, including its time boundaries."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu._temporal import change_a, detect_a, forecast_a, impute_a, monitor_a
from panelary import pyra


def _recordings(n: int = 90) -> pl.DataFrame:
    rng = np.random.default_rng(43)
    return pl.DataFrame(
        {
            "id": ["A"] * n + ["B"] * n,
            "t": list(range(n)) * 2,
            "a": rng.normal(size=n * 2),
            "b": rng.normal(size=n * 2),
        }
    )


def test_series_hides_dummy_keys_and_keeps_the_interval_warning() -> None:
    pytest.importorskip("scipy")
    with pytest.warns(UserWarning, match="single entity"):
        default = forecast_a([10.0, 11.0, 12.0, 14.0, 11.0])
    assert default.columns == ["horizon", "mean", "lower", "upper"]
    assert default["horizon"].to_list() == [1]


def test_wide_forecast_preserves_time_and_respects_target_choice() -> None:
    pytest.importorskip("scipy")
    start = date(2025, 1, 1)
    df = (
        _recordings(30)
        .head(30)
        .drop("id")
        .rename({"t": "date"})
        .with_columns(date=pl.Series([start + timedelta(days=i) for i in range(30)]))
    )
    with pytest.warns(UserWarning, match="single entity"):
        both = forecast_a(df.reverse().lazy(), horizon=2)
        single = forecast_a(df, column="a", horizon=2)
    assert single.columns == ["horizon", "date", "mean", "lower", "upper"]
    assert single["date"].to_list() == [start + timedelta(days=i) for i in (30, 31)]
    assert both["target"].to_list() == ["a", "a", "b", "b"]
    assert_frame_equal(both.filter(pl.col("target") == "a").drop("target"), single)


def test_forecast_matches_pyra_and_uses_only_visible_revisions() -> None:
    pytest.importorskip("scipy")
    df = _recordings(32).drop("b")
    history = df.with_columns(released="t")
    future = history.head(1).with_columns(released=pl.lit(32, pl.Int64), a=1e12)
    inputs = pl.concat([history, future]).reverse()
    got = forecast_a(inputs, horizon=3, as_of=31, available_at="released", season=4)
    expected = pyra.forecast(df, horizon=3, column="a", season=4)
    assert_frame_equal(got, expected)
    with pytest.raises(ValueError, match="published after"):
        forecast_a(inputs, as_of=32, available_at="released", live=True)


def test_ragged_forecast_cannot_see_another_series_growing() -> None:
    pytest.importorskip("scipy")
    data = _recordings(48).drop("b")
    history = data.filter(pl.col("t") < 30)
    later = data.filter((pl.col("id") == "B") & (pl.col("t") >= 30)).with_columns(
        a=pl.col("a") + 100.0
    )
    early = forecast_a(history, horizon=3)
    ragged = forecast_a(pl.concat([history, later]), horizon=3)
    first = pl.col("id") == "A"
    assert_frame_equal(ragged.filter(first), early.filter(first))
    assert ragged.filter(~first)["t"].to_list() == [48, 49, 50]


def test_tensor_forecast_preserves_group_and_channel_identities() -> None:
    pytest.importorskip("scipy")
    tensor = np.random.default_rng(1).normal(size=(2, 24, 2))
    out = forecast_a(tensor, horizon=2)
    assert out.height == 8
    assert set(out["target"]) == {"value_0", "value_1"}
    assert set(out["entity"]) == {0, 1}
    assert "step" not in out
    transposed = forecast_a(tensor.transpose(1, 0, 2), horizon=2, time_axis=0)
    assert_frame_equal(out, transposed)
    one = forecast_a(tensor[:, :, 1], kind="panel", horizon=2)
    assert_frame_equal(out.filter(pl.col("target") == "value_1").drop("target"), one)


def test_forecast_fails_on_incompatible_inputs() -> None:
    with pytest.raises(ValueError, match="one target"):
        forecast_a(_recordings(), column="a", columns=["a", "b"])
    with pytest.raises(ValueError, match="at least 4"):
        forecast_a([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="missing or infinite"):
        forecast_a([1.0, 2.0, np.inf, 4.0])
    with pytest.raises(ValueError, match="Rename"):
        forecast_a(_recordings().rename({"id": "target"}), entity="target")


def test_impute_defaults_keep_early_gaps_and_never_read_the_future() -> None:
    values = np.random.default_rng(0).normal(size=270)
    values[[5, 250]] = np.nan
    before = impute_a(values[:255], live=True)
    assert before.columns == ["value"]
    assert np.isnan(before["value"][5])
    assert np.isfinite(before["value"][250])
    values[255:] = 1e8
    assert_frame_equal(impute_a(values).head(255), before)
    assert_frame_equal(impute_a(values, as_of=254), before)
    assert np.isnan(values[250])


def test_imputation_forwards_season_and_warmup_per_entity() -> None:
    df = _recordings().with_columns(
        pl.when(pl.col("t") != 65).then(pl.col("a")).alias("a")
    )
    expected = pyra.impute(df, warmup=60, season=(7,))
    got = impute_a(df.reverse(), warmup=60, season=(7,))
    assert_frame_equal(got, expected)
    assert got["a"].null_count() == 0
    assert_frame_equal(
        got.filter(pl.col("id") == "A"), impute_a(df.head(90), warmup=60, season=(7,))
    )


def test_live_monitor_matches_pyra_and_preserves_past_alarms() -> None:
    df = _recordings()
    got = monitor_a(df.reverse(), history=40, anomaly=True, live=True)
    assert_frame_equal(got, pyra.monitor(df, history=40, anomaly=True))
    early = monitor_a(df, history=40, anomaly=True, as_of=63)
    assert_frame_equal(early, got.filter(pl.col("t") <= 63))
    assert early["alarm"].null_count() == 80


@pytest.mark.parametrize("method", [monitor_a, impute_a])
def test_late_releases_prevent_live_replay(method) -> None:
    df = _recordings(230).with_columns(available_at=pl.col("t") + 1)
    with pytest.raises(ValueError, match="published after"):
        method(df, as_of=225, live=True)
    with pytest.warns(UserWarning, match="published after"):
        snap = method(df, as_of=225)
    assert snap["t"].max() == 224


@pytest.mark.parametrize("method", [detect_a, change_a])
def test_offline_methods_refuse_live_use(method) -> None:
    with pytest.raises(ValueError, match="offline.*ng.monitor"):
        method([1.0], live=True)


def test_offline_methods_only_read_the_requested_recording() -> None:
    df = _recordings(240)
    cutoff = 161
    early = df.filter(pl.col("t") <= cutoff)
    assert_frame_equal(
        detect_a(df, normal=60, as_of=cutoff),
        pyra.detect(early, normal=60),
    )
    assert_frame_equal(
        change_a(df, dependence=True, as_of=cutoff),
        pyra.change(early, dependence=True),
    )


def test_undated_recordings_expose_event_positions_only_where_needed() -> None:
    data = np.random.default_rng(42).normal(size=(340, 2))
    data[160:] += 9
    assert detect_a(data, normal=100).columns == ["value_0", "value_1", "anomaly_score"]
    changes = change_a(data)
    assert changes.columns == ["step", "strength"]
    assert 160 in changes["step"]
    assert monitor_a(pl.Series("load", data[:, 0])).columns == [
        "load",
        "alarm",
        "alarm_score",
        "regime",
    ]
