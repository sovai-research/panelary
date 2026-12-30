"""Check the optional models at the public entry point against independent controls."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu import ng


def test_ns_entity_ids_remain_distinct():
    ids = pl.Series([1, 2]).cast(pl.Datetime("ns"))
    q = pl.DataFrame({"id": ids, "at": [3, 3]})
    events = pl.DataFrame({"id": ids, "at": [1, 2], "v": [100, 200]})
    out = ng.history_features(
        q, events, entity="id", time="at", column="v", available_at="at"
    )
    assert out["v_mean"].to_list() == [100, 200]


def test_carry_expires_and_does_not_recycle_estimates():
    assert ng.fill_history([1.0, 3.0, None, None, None], window=2, method="last")[
        "value"
    ].to_list() == [1.0, 3.0, 3.0, 3.0, None]
    with pytest.raises(ValueError, match="weighted"):
        ng.fill_history([1.0, 3.0], method="last", season=2)
    big = 1.6e308
    assert ng.fill_history([big, big, None])["value"][-1] == big


@pytest.mark.parametrize("point", ["last", "weighted", "recent"])
def test_delayed_calibration_replays_inner_training_and_ignores_the_future(point):
    data = np.random.default_rng(202).normal(size=76).cumsum()
    h, period, delay = 2, 4, 3
    options = {
        "point": point,
        "horizon": h,
        "season": period,
        "delay": delay,
        "windows": 4,
    }
    pred = ng.calibrate_forecast(data, **options)
    future = np.r_[data, 1e6, np.nan]
    assert_frame_equal(
        pred, ng.calibrate_forecast(future, as_of=len(data) - 1, **options)
    )

    # Recreate every candidate without the implementation cache. The most
    # recent delay labels may be inputs but cannot influence the weights.
    def base(t):
        y = data[:t]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="PyraForecast: with a single entity"
            )
            mean = ng.forecast_a(y, horizon=h, season=period)["mean"].to_numpy()
        s = y[-period : -period + h]
        return np.stack(
            [
                mean,
                np.repeat(y[-1], h),
                s,
                s + y[-h:].mean() - y[-period - h : -period].mean(),
            ]
        )

    def choose(t):
        if point == "last":
            return np.full(h, data[t - 1])
        history = range(t - delay - 8 * h, t - delay, h)
        losses = np.array([np.abs(base(j) - data[j : j + h]) for j in history]).mean(
            axis=(0, 2)
        )
        return (
            base(t)[losses.argmin()]
            if point == "recent"
            else np.average(base(t), axis=0, weights=1 / np.maximum(losses, 1e-12))
        )

    end = len(data) - delay
    errors = np.stack(
        [np.abs(choose(k) - data[k : k + h]) for k in range(end - 4 * h, end, h)]
    )
    np.testing.assert_allclose(pred["mean"], choose(len(data)))
    np.testing.assert_allclose(pred["upper"] - pred["mean"], errors.max(axis=0))


def test_inner_errors_ignore_publications_beyond_their_feedback_cutoff():
    t = np.arange(90)
    values = np.sin(t / 4) + t / 15
    frame = pl.DataFrame({"t": t, "posted": t, "x": values})
    opt = {
        "time": "t",
        "available_at": "posted",
        "as_of": 89,
        "horizon": 2,
        "season": 4,
        "delay": 4,
        "windows": 4,
        "point": "weighted",
    }
    revision = pl.DataFrame({"t": [7], "posted": [88], "x": [8000.0]})
    left = ng.calibrate_forecast(frame, **opt)
    right = ng.calibrate_forecast(pl.concat([frame, revision]), **opt)
    # The current point may react to the correction. Old origin fits and
    # their feedback predate it, so their estimated radii are unchanged.
    np.testing.assert_allclose(
        left["upper"] - left["mean"], right["upper"] - right["mean"]
    )
    with pytest.raises(ValueError, match="point"):
        ng.calibrate_forecast(values, point="outside")


def test_new_operations_do_not_redirect_a_generation():
    assert ng.models()["forecast"]["call"] == "forecast_a"
    assert ng.models()["impute"]["call"] == "impute_a"
    u, v = ng.text_features(["low tide", "high tide"], ["new tide"])
    assert u.shape[1] == v.shape[1]
    assert ng.token_head([[0.0, 1.0], [2.0, 0.0]]).predict([[0, 1]]).tolist() == [0]
