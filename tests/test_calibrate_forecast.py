"""Forecast calibration uses released, regular histories at every fit."""

import warnings

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu import ng
from nogpu._calibrate import calibrate_forecast


def _native(data, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="PyraForecast: with a single entity")
        warnings.filterwarnings("ignore", message="Some readings were published after")
        return ng.forecast_a(data, **kwargs)


def _example():
    y = np.random.default_rng(42).normal(size=40).cumsum() + 30
    return pl.DataFrame(
        {"id": ["a"] * 40, "time": range(40), "available_at": range(40), "y": y}
    )


@pytest.mark.parametrize("delay", [0, 3])
def test_same_mean_and_delayed_horizon_order_statistics(delay):
    y = _example()["y"].to_numpy()
    point = _native(y, horizon=3, season=4)
    result = calibrate_forecast(y, horizon=3, season=4, windows=8, delay=delay)
    assert_frame_equal(
        result.select("horizon", "mean"), point.select("horizon", "mean")
    )
    end = len(y) - delay
    errors = []
    for t in range(end - 24, end, 3):
        mu = _native(y[:t], horizon=3, season=4)["mean"].to_numpy()
        errors.append(abs(y[t : t + 3] - mu))
    # ceil(0.8 * 9) = 8, separately for each step ahead.
    radius = np.sort(errors, axis=0)[7]
    np.testing.assert_allclose(result["lower"], point["mean"].to_numpy() - radius)
    np.testing.assert_allclose(result["upper"], point["mean"].to_numpy() + radius)


def test_each_fit_and_feedback_use_the_correct_vintage():
    frame = _example()
    # History revision at 34 can only affect origins from 34 on. A revision
    # at 39 belongs to the current fit but crosses the feedback cutoff at 37.
    revisions = pl.DataFrame(
        {"id": ["a", "a"], "time": [29, 36], "available_at": [34, 39], "y": [93.0, 1e5]}
    )
    raw = pl.concat([frame, revisions])
    point = _native(raw, horizon=2, as_of=39)
    result = calibrate_forecast(raw.lazy(), horizon=2, windows=4, delay=2, as_of=39)
    assert_frame_equal(
        result.select("id", "time", "horizon", "mean"),
        point.select("id", "time", "horizon", "mean"),
    )

    # Reimplement the publication queue directly from the original numbers.
    truth = frame["y"].to_numpy().copy()
    truth[29] = 93.0
    errors = []
    for t in (30, 32, 34, 36):
        train = (truth if t - 1 >= 34 else frame["y"].to_numpy())[:t]
        mu = _native(train, horizon=2)["mean"].to_numpy()
        errors.append(abs(truth[t : t + 2] - mu))
    radius = np.max(errors, axis=0)
    np.testing.assert_allclose(result["upper"] - result["mean"], radius)
    np.testing.assert_allclose(result["mean"] - result["lower"], radius)


def test_future_entity_revision_and_array_types_cannot_change_the_forecast():
    history = _example().head(28)
    future = pl.DataFrame(
        {
            "id": ["a", "b", "a"],
            "time": [5, 29, 32],
            "available_at": [28, 29, 32],
            "y": [-1e7, None, np.nan],
        }
    )
    expected = calibrate_forecast(history, as_of=27)
    assert_frame_equal(
        expected, calibrate_forecast(pl.concat([future, history.reverse()]), as_of=27)
    )
    y = history["y"].to_list()
    assert_frame_equal(
        calibrate_forecast(y), calibrate_forecast(y + ["unknown"], as_of=27)
    )


def test_publication_clock_retains_nanoseconds():
    frame = _example().with_columns(
        pl.col("time", "available_at").cast(pl.Datetime("ns"))
    )
    opts = {"as_of": frame["time"].slice(27, 1)}
    late = frame.head(1).with_columns(
        pl.lit(28).cast(pl.Datetime("ns")).alias("available_at"),
        pl.lit(-1e6).alias("y"),
    )
    assert_frame_equal(
        calibrate_forecast(frame, **opts),
        calibrate_forecast(pl.concat([late, frame]), **opts),
    )


def test_reject_unavailable_historical_reading_even_if_present_today():
    data = _example().with_columns(
        pl.when(pl.col("time") == 21)
        .then(25)
        .otherwise(pl.col("time"))
        .alias("available_at")
    )
    with pytest.raises(ValueError, match="unavailable at a calibration origin"):
        calibrate_forecast(data, as_of=39)


@pytest.mark.parametrize(
    "bad",
    [
        {"windows": 3},
        {"horizon": True},
        {"season": 1.5},
        {"delay": -1},
        {"delay": np.bool_(True)},
    ],
)
def test_invalid_steps(bad):
    with pytest.raises(ValueError, match="whole number"):
        calibrate_forecast(range(64), **bad)


def test_minimum_history_irregular_missing_and_ambiguous_histories():
    with pytest.raises(ValueError, match="at least 32"):
        calibrate_forecast(range(31), windows=8, horizon=2, season=7, delay=2)
    data = _example().drop("available_at")
    with pytest.raises(ValueError, match="evenly spaced"):
        calibrate_forecast(data.filter(pl.col("time") != 14))
    with pytest.raises(ValueError, match="missing or infinite"):
        calibrate_forecast([1.0] * 20 + [np.nan])
    with pytest.raises(ValueError, match="one entity"):
        calibrate_forecast(
            pl.concat([data, data.with_columns(pl.lit("b").alias("id"))])
        )
    both = data.with_columns(pl.col("y").alias("z"))
    with pytest.raises(ValueError, match="one target"):
        calibrate_forecast(both)
    assert_frame_equal(calibrate_forecast(data), calibrate_forecast(both, column="z"))


def test_lazy_panel_snapshot_keeps_user_keys_and_rejects_conflicts():
    from nogpu.core.panel_frame import PanelFrame

    historical = _example().rename({"id": "store", "time": "at"})
    panel = PanelFrame(historical.lazy(), entity="store", time="at")
    expected = calibrate_forecast(historical, entity="store", time="at", as_of=30)
    assert_frame_equal(calibrate_forecast(panel, as_of=30), expected)
    with pytest.raises(ValueError, match="conflict"):
        calibrate_forecast(panel, time="another", as_of=30)
