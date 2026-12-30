"""One tick can move a release across a prediction boundary."""

from datetime import datetime, timezone

import numpy as np
import polars as pl
import pytest

from nogpu._inputs import inspect, prepare
from nogpu._stream import fill_history


def ticks(values, unit="ns", zone=None):
    return pl.Series(values).cast(pl.Datetime(unit, zone))


@pytest.mark.parametrize(
    "cutoff",
    [
        datetime(1970, 1, 1, microsecond=1),
        "1970-01-01T00:00:00.000001",
        np.datetime64("1970-01-01T00:00:00.000001"),
        ticks([1], "us"),
    ],
)
def test_coarse_cutoff_does_not_admit_a_later_nanosecond(cutoff):
    frame = pl.DataFrame({"time": ticks([999, 1000, 1001]), "v": [1, 2, 3]})
    visible = prepare(frame, task="forecast", as_of=cutoff).frame
    assert visible["v"].to_list() == [1, 2]


@pytest.mark.parametrize(
    "cutoff",
    [
        "1970-01-01T00:00:00.000000002",
        np.datetime64("1970-01-01T00:00:00.000000002"),
        ticks([2]),
    ],
)
def test_iso_data_and_cutoff_retain_distinct_ticks(cutoff):
    times = ["1970-01-01T00:00:00.00000000" + i for i in "123"]
    rows = {"time": times, "v": [1, 2, 3]}
    visible = prepare(rows, task="forecast", as_of=cutoff).frame
    assert visible["v"].to_list() == [1, 2]
    assert visible["time"].to_physical().to_list() == [1, 2]


@pytest.mark.parametrize("event_unit", ["us", "ms"])
def test_release_one_tick_after_decision_excluded_at_every_row(event_unit):
    scale = 1000 if event_unit == "us" else 1_000_000
    frame = pl.DataFrame(
        {
            "time": ticks([1, 1, 2], event_unit),
            "posted": ticks([scale, scale + 1, 2 * scale]),
            "v": [1.0, 99.0, None],
        }
    )
    assert fill_history(frame, available_at="posted")["v"].to_list() == [1.0, 1.0]
    snapshot = prepare(
        frame, task="forecast", available_at="posted", as_of=ticks([1], event_unit)
    ).frame
    assert snapshot["v"].to_list() == [1.0]


def test_historical_label_cannot_cross_a_coarser_cutoff():
    frame = pl.DataFrame(
        {
            "time": ticks([1, 2], "us"),
            "published": ticks([3000, 3001]),
            "x": [1, 2],
            "y": [10, 20],
        }
    )
    summary = inspect(
        frame, task="select", known_at="published", target="y", as_of=ticks([3], "us")
    )
    assert summary["rows"] == 1
    assert summary["profile"]["x"]["mean"] == 1


def test_aware_cutoff_keeps_zone_and_nanoseconds():
    frame = pl.DataFrame(
        {
            "time": [
                "1970-01-01T01:00:00.000001000+01:00",
                "1970-01-01T00:00:00.000001001Z",
            ],
            "v": [1, 2],
        }
    )
    cutoff = datetime(1970, 1, 1, microsecond=1, tzinfo=timezone.utc)
    assert prepare(frame, task="forecast", as_of=cutoff).frame["v"].to_list() == [1]
    with pytest.raises(ValueError, match="awareness"):
        prepare(frame, task="forecast", as_of="1970-01-01T00:00:00.000001001")


@pytest.mark.parametrize(
    "iso", ["2501-01-01T00:00:00.000000001", "1970-01-01T00:00:00.0000000001"]
)
def test_reject_unrepresentable_clocks_instead_of_wrapping_or_truncating(iso):
    with pytest.raises(ValueError, match="nanosecond"):
        prepare({"time": [iso], "v": [1]}, task="forecast")
    with pytest.raises(ValueError, match="nanosecond"):
        prepare(
            pl.DataFrame({"time": ticks([0]), "v": [1]}), task="forecast", as_of=iso
        )


def test_integral_float_cutoff_keeps_the_next_integer_hidden():
    t = 2**53
    frame = pl.DataFrame({"time": [t, t + 1], "v": [1, 2]})
    visible = prepare(frame, task="forecast", as_of=float(t)).frame
    assert visible["v"].to_list() == [1]


def test_fractional_cutoff_does_not_round_up_to_next_float32_tick():
    t = 2**24
    frame = pl.DataFrame(
        {"time": pl.Series([t, t + 2, t + 4], dtype=pl.Float32), "v": [1, 2, 3]}
    )
    visible = prepare(frame, task="forecast", as_of=t + 3.75).frame
    assert visible["v"].to_list() == [1, 2]


def test_unsafe_mixed_numeric_clocks_fail_before_a_release_can_leak():
    t = 2**53
    data = pl.DataFrame(
        {"time": [float(t), float(t + 2)], "posted": [t + 1, t + 2], "v": [1, None]}
    )
    with pytest.raises(ValueError, match="precision"):
        fill_history(data, available_at="posted")
    with pytest.raises(ValueError, match="precision"):
        prepare(data.drop("posted"), task="forecast", as_of=t + 1)
    regular = pl.DataFrame({"time": [0.0, 1.0], "posted": [0, 1], "v": [1, None]})
    assert fill_history(regular, available_at="posted")["v"].to_list() == [1.0, 1.0]
