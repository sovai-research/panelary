"""Future replacements, release clocks and within-entity diagnostics."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl
import pytest

from nogpu._profile import channel_profile, profile


@pytest.mark.parametrize("period", [2, 3, 7, 12, 24, 96, 128])
def test_period_finds_fundamental_with_drift(period: int) -> None:
    time = np.arange(8 * period, dtype=np.float64)
    x = 0.2 * time + np.cos(time * 2 * np.pi / period)
    s = channel_profile(x)
    assert s["period"] == period
    assert s["strength"] == pytest.approx(1.0)


def test_period_abstains_on_smooth_short_noisy_or_gappy_signals() -> None:
    t = np.arange(200)
    incomplete = np.cos(2 * np.pi * t / 7)
    incomplete[180] = np.nan
    for x in (
        np.ones(200),
        t,
        t**2,
        np.exp(t / 100),
        np.random.default_rng(42).standard_normal(200),
        np.tile([0, 1], 4),
        incomplete,
    ):
        result = channel_profile(x)
        assert result["period"] is result["strength"] is None


def test_serial_window_is_bounded_but_missingness_uses_visible_history() -> None:
    x = np.r_[np.full(200, np.nan), np.tile([0, 1], 256)]
    r = channel_profile(x)
    assert r["period"] == 2
    assert r["missing_fraction"] == pytest.approx(200 / len(x))
    assert r["zero_fraction"] == 0.5


def test_gaps_do_not_create_spurious_neighbours() -> None:
    s = channel_profile(np.array([1, 2, 3, np.nan, 0, np.inf, -np.inf]))
    assert s["lag1"] is None  # Only two adjacent pairs
    assert s["trailing_missing"] == 2
    assert s["missing_fraction"] == pytest.approx(3 / 7)
    assert s["zero_fraction"] == 0.25


def test_missing_and_extreme_values_always_serialize() -> None:
    limit = np.finfo(np.float64).max
    x = np.array([[np.nan, limit], [np.inf, -limit], [-np.inf, 0.0]])
    result = profile(x, task="forecast")
    json.dumps(result, allow_nan=False)
    empty = result["profile"]["value_0"]
    assert empty["missing_fraction"] == 1
    assert empty["zero_fraction"] is empty["scale"] is None
    assert empty["trailing_missing"] == 3
    assert result["profile"]["value_1"]["scale"] == pytest.approx(
        limit * np.sqrt(2 / 3)
    )


def test_unordered_rows_and_categories_have_no_serial_features() -> None:
    frame = pl.DataFrame(
        {
            "city": ["secret", None, "secret", "west"],
            "amount": [1, 0, 0, 2],
            "label": [10, 20, 30, 40],
        }
    ).with_columns(pl.col("city").cast(pl.Enum(["secret", "west", "unseen"])))
    p = profile(frame.lazy())
    encoded = json.dumps(p, allow_nan=False)
    assert "secret" not in encoded and "unseen" not in encoded
    assert not p["ordered"] and p["regular"] is None
    assert p["dimensions"] == 2 and p["numeric_dimensions"] == 1
    assert p["profile"]["city"]["distinct"] == 2
    assert p["profile"]["city"]["missing_fraction"] == 0.25
    assert p["profile"]["amount"]["zero_fraction"] == 0.5
    assert "period" not in p["profile"]["amount"]
    assert "lag1" not in p["profile"]["amount"]
    assert p == profile(frame.reverse())


def test_matrix_order_requires_an_explicit_time_axis_or_temporal_task() -> None:
    data = np.column_stack((np.arange(24), np.tile([1, 2, 3], 8)))
    assert not profile(data)["ordered"]
    assert not profile(data, task="cluster")["ordered"]
    temporal = profile(data.T, time_axis=1, as_of=20)
    assert temporal["ordered"] and temporal["dimensions"] == 2
    assert temporal["profile"]["value_1"]["period"] == 3
    assert temporal["profile"] == profile(data, task="forecast", as_of=20)["profile"]


def test_panel_never_connects_two_entities_or_exposes_ids() -> None:
    frame = pl.DataFrame(
        {
            "id": ["private-a", "private-b"] * 4 + ["private-b"],
            "time": [1, 1, 2, 2, 3, 3, 4, 4, 5],
            "x": [2, 102, 2, 102, 2, 102, 2, 102, None],
        }
    )
    result = profile(frame.reverse())
    assert result == profile(frame)
    assert "private" not in json.dumps(result, allow_nan=False)
    assert (result["min_length"], result["median_length"], result["max_length"]) == (
        4,
        4.5,
        5,
    )
    assert result["regular"] is True
    stats = result["profile"]["x"]
    assert stats["trend"] is stats["lag1"] is stats["period"] is None
    assert stats["within_scale"] == 0
    assert stats["between_scale"] == pytest.approx(50)
    assert stats["trailing_missing"] == 0.5
    assert stats["max_trailing_missing"] == 1


def test_irregular_clock_uses_exact_ticks_and_abstains() -> None:
    time = 1_700_000_000_000_000_000 + np.arange(42)
    stamp = pl.Series("time", time).cast(pl.Datetime("ns"))
    exact = pl.DataFrame({"time": stamp, "x": np.arange(42) % 7})
    assert profile(exact)["profile"]["x"]["period"] == 7
    time[-1] += 1
    uneven = exact.with_columns(pl.Series("time", time).cast(pl.Datetime("ns")))
    p = profile(uneven)
    assert p["regular"] is False
    s = p["profile"]["x"]
    assert s["period"] is s["strength"] is s["trend"] is s["lag1"] is None


def test_period_needs_majority_and_does_not_average_disagreeing_histories() -> None:
    time = np.arange(84)
    tensor = np.stack((time % 7, time % 12, time % 7))[:, :, None]
    split = profile(tensor[:2])["profile"]["value_0"]
    assert split["period"] is None and split["period_fraction"] == 0.5
    majority = profile(tensor)["profile"]["value_0"]
    assert majority["period"] == 7 and majority["period_fraction"] == pytest.approx(
        2 / 3
    )


def test_bounded_panel_sample_and_full_input_counts() -> None:
    data = np.arange(100 * 40).reshape(100, 40)
    p = profile(data, kind="panel")
    assert p["entities"] == 100 and p["entities_profiled"] == 64
    assert p["rows"] == data.size
    assert p["profile"]["value"]["distinct"] == data.size
    assert p == profile(data, kind="panel")


def test_tensor_cutoff_precedes_channel_dtype_inference() -> None:
    prefix = [[[1], [2], [3]], [[4], [5], [6]]]
    poisoned: list[list[list[Any]]] = [
        [[1], [2], [3], ["future"]],
        [[4], [5], [6], [1e99]],
    ]
    assert profile(poisoned, as_of=2) == profile(prefix, as_of=2)


def test_forecast_does_not_see_late_revisions_or_new_entities() -> None:
    history = [
        {"id": "a", "time": 1, "available_at": 1, "x": 1},
        {"id": "a", "time": 1, "available_at": 2, "x": 2},
        {"id": "a", "time": 2, "available_at": 2, "x": 4},
    ]
    later = [
        {"id": "a", "time": 1, "available_at": 3, "x": "revised"},
        {"id": "b", "time": 4, "available_at": 4, "x": 1e99},
        {"id": "a", "time": 5, "available_at": 1, "x": 1e100},
    ]
    expected = profile(history, task="forecast", as_of=2)
    assert expected["profile"]["x"]["mean"] == 3
    assert expected == profile(history + later, task="forecast", as_of=2)


@pytest.mark.parametrize("task", ["auto", "predict", "select"])
def test_supervised_cutoff_precedes_feature_inference_and_hides_labels(
    task: str,
) -> None:
    def run(future: Any, label: str) -> dict[str, Any]:
        return profile(
            {
                "time": [5, 4, 3, 2, 1, 6],
                "published": [5, 4, 4, 2, 1, 6],
                "released": [6, 8, 4, 5, 2, 7],
                "outcome": [None, label, label, label, label, label],
                "x": [future, future, future, 2, 1, future],
            },
            task=task,
            as_of=5,
            known_at="released",
            available_at="published",
            target="outcome",
        )

    expected = run(0, "red")
    assert expected["rows"] == 2
    assert expected["columns"] == ["x"]
    assert expected["profile"]["x"]["mean"] == 1.5
    assert run("future", "blue") == expected


def test_unlabelled_queries_do_not_influence_table_or_schema() -> None:
    data = {"x": [1.0, 2.0], "actual": [True, False]}
    queries = {"x": [1.0, 2.0, "future"], "actual": [True, False, None]}
    assert profile(queries, target="actual") == profile(data, target="actual")
    with pytest.raises(ValueError, match="target"):
        profile(queries, task="predict")
    with pytest.raises(ValueError, match="known_at"):
        profile({"time": [1, 2], **data}, target="actual", as_of=2)
