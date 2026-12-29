"""PyraDetect reads the whole recording; PyraMonitor only ever looks back."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from itertools import cycle, repeat

import numpy as np
import polars as pl
import pytest

import panelary as pn
from panelary.pyra import (
    PyraDetect,
    PyraMonitor,
)
from panelary.pyra import (
    detect as pyra_detect,
)
from panelary.pyra import (
    monitor as pyra_monitor,
)

OUTPUTS = ("alarm", "alarm_score", "regime")


def _noise(n: int, d: int) -> np.ndarray:
    """Even noise in [-0.5, 0.5) from arithmetic alone, the same on any machine."""
    i = np.arange(1, n * d + 1).reshape(n, d)
    return (i * i * 0.6180339887498949) % 1.0 - 0.5


def _machine(n: int = 400) -> np.ndarray:
    """Two cycles. Channel 0 stalls in rows 260-274, channel 1 spikes at 330."""
    t = np.arange(n)
    x = np.column_stack((np.sin(2 * np.pi * t / 25), np.cos(2 * np.pi * t / 40)))
    x += 0.3 * _noise(n, 2)
    x[260:275, 0] = 0.1
    x[330, 1] += 3.0
    return x


def _stream(n: int = 1000) -> np.ndarray:
    """The level is up in rows 500-699, the spread is up from row 850."""
    x = 2.0 * _noise(n, 2)
    x[500:700] += 1.5
    x[850:] *= 3.0
    return x


# --------------------------------------------------------------------------- #
# The same numbers as the lab's prototype
#
# The expected values below were printed by the prototype that nogpu.ai
# measured (its pure NumPy path, NumPy 2.6), not by this package. Its settings
# were the ones behind the published rows: the compact reference with a normal
# stretch, no reference without one, and the activity mode for the monitor. The
# tolerance leaves room for another BLAS: rounding in the last digit of the
# input moves these scores by about 1e-7.
# --------------------------------------------------------------------------- #
_ROWS = [0, 100, 199, 230, 262, 268, 300, 330, 331, 399]


def test_golden_with_a_normal_stretch() -> None:
    model = PyraDetect().fit(_machine()[:200])
    score = model.score_offline(_machine())
    expected = [
        *(-0.442375944, -0.101634722, 0.205613031, 0.745557411, 13.380387682),
        *(20.041878799, 3.125328042, 11.405169514, 9.291803613, -0.402768064),
    ]
    np.testing.assert_allclose(score[_ROWS], expected, atol=1e-5)
    assert model.channels_[_ROWS].tolist() == [1, 1, 0, 0, 0, 0, 1, 1, 1, 0]
    assert model.widths_[_ROWS].tolist() == [40, 8, 24, 25, 25, 25, 40, 8, 8, 8]
    assert model.periods_ == [25, 40]
    assert score.argmax() == 269


def test_golden_without_a_normal_stretch() -> None:
    model = PyraDetect()
    score = model.score_offline(_machine())
    expected = [
        *(1.422488451, 1.066356058, 0.717477804, 0.612161167, 4.93143651),
        *(6.159971314, 2.888651113, 7.489956071, 6.990289375, 0.0),
    ]
    np.testing.assert_allclose(score[_ROWS], expected, atol=1e-5)
    assert model.channels_[_ROWS].tolist() == [1, 1, 1, 1, 0, 0, 0, 1, 1, 0]
    assert model.periods_ == [25, 40]
    assert score.argmax() == 330


def test_golden_monitor() -> None:
    model = PyraMonitor().fit(_stream()[:300], anomaly=True)
    out = model.update(_stream()[300:])
    alarms = np.flatnonzero(out["alarm"])
    assert (alarms + 300).tolist() == [506, 706, 866]
    # The state that comes back at row 700 gets its old number.
    assert out["regime"][alarms + model.regime_delay_].tolist() == [1, 0, 2]
    assert (model.window_, model.cooldown_, model.regime_delay_) == (8, 40, 16)
    rows = [0, 100, 199, 205, 215, 300, 402, 410, 555, 570, 699]
    alarm_score = [
        *(0.302440561, 0.253586498, 0.406853523, 0.912390617, 1.084078212),
        *(0.313394326, 0.608638454, 1.238421212, 0.689232592, 1.229905223),
        0.29622563,
    ]
    anomaly_score = [
        *(2.27075787, 1.604996781, 1.992494783, 7.115678605, 9.485016688),
        *(22.836840889, 19.002293579, 16.215884867, 9.173924355, 6.869950975),
        10.234715047,
    ]
    np.testing.assert_allclose(out["alarm_score"][rows], alarm_score, atol=1e-6)
    np.testing.assert_allclose(out["anomaly_score"][rows], anomaly_score, atol=1e-6)
    assert out["anomaly"].sum() == 418
    np.testing.assert_array_equal(
        out["anomaly"], out["anomaly_score"] > model.anomaly_limit_
    )


# --------------------------------------------------------------------------- #
# What each may look at
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("told", [False, True])
def test_detect_is_offline_later_rows_do_change_earlier_scores(told: bool) -> None:
    x = _machine()
    model = PyraDetect().fit(x[:200]) if told else PyraDetect()
    whole = model.score_offline(x)
    assert not np.allclose(model.score_offline(x[:300]), whole[:300])
    changed = x.copy()
    changed[350:] *= 5
    assert not np.allclose(model.score_offline(changed)[:300], whole[:300])


def _live(kind: str, d: int) -> np.ndarray:
    rng = np.random.default_rng([len(kind), d])
    x = rng.normal(size=(900, d))
    if kind == "cycle":
        x = np.sin(np.arange(900)[:, None] / rng.uniform(2, 9, d)) + 0.1 * x
    if kind == "drift":
        x = x.cumsum(0) / 5
    x[500:650] += 3
    x[760:] *= 3
    return x


@pytest.mark.parametrize("d", [1, 2, 17])
@pytest.mark.parametrize("kind", ["noise", "cycle", "drift"])
@pytest.mark.parametrize("sizes", [(1,), (1, 7, 2, 64, 3, 150)])
def test_monitor_in_batches_is_the_same_as_in_one_call(kind, d, sizes) -> None:
    x = _live(kind, d)
    whole = PyraMonitor().fit(x[:300], anomaly=True).update(x[300:])
    model = PyraMonitor().fit(x[:300], anomaly=True)
    parts, at = [], 300
    for size in repeat(1) if sizes == (1,) else cycle(sizes):
        if at >= len(x):
            break
        parts.append(model.update(x[at : at + size]))
        at += size
    for key, expected in whole.items():
        got = np.concatenate([p[key] for p in parts])
        np.testing.assert_array_equal(got, expected, err_msg=key)


@pytest.mark.parametrize("d", [1, 3])
def test_monitor_never_revises_an_earlier_row(d: int) -> None:
    x = _live("noise", d)
    whole = PyraMonitor().fit(x[:300], anomaly=True).update(x[300:])
    assert whole["alarm"].any()
    first = int(np.flatnonzero(whole["alarm"])[0])
    # Cut right at the alarm, inside the wait for a number, and later.
    for stop in (1, first, first + 1, first + 5, 400):
        short = PyraMonitor().fit(x[:300], anomaly=True).update(x[300 : 300 + stop])
        other = x.copy()
        other[300 + stop :] = 1e6
        wild = PyraMonitor().fit(other[:300], anomaly=True).update(other[300:])
        for key, expected in whole.items():
            np.testing.assert_array_equal(short[key], expected[:stop], err_msg=key)
            np.testing.assert_array_equal(
                wild[key][:stop], expected[:stop], err_msg=key
            )


def test_monitor_does_not_depend_on_memory_layout_or_on_its_input_later() -> None:
    x = _live("noise", 3)
    expected = PyraMonitor().fit(x[:300]).update(x[300:])
    order = np.asfortranarray(x)
    model = PyraMonitor().fit(order[:300])
    first = order[300:500].copy()
    parts = [model.update(first)]
    first[:] = np.nan  # the caller reuses its buffer
    parts.append(model.update(order[500:]))
    for key in expected:
        got = np.concatenate([p[key] for p in parts])
        np.testing.assert_array_equal(got, expected[key])


# --------------------------------------------------------------------------- #
# What they find
# --------------------------------------------------------------------------- #
def test_explain_adds_up_to_the_score() -> None:
    x = _machine()
    for model in (PyraDetect(), PyraDetect().fit(x[:200])):
        score = model.score_offline(x)
        for i in (0, 265, 330, -1):
            parts = model.explain(i)
            assert parts.pop("score") == score[i]
            assert parts.pop("channel") == model.channels_[i]
            assert parts.pop("width") == model.widths_[i]
            assert sum(parts.values()) == pytest.approx(score[i])
    assert model.explain(330)["impulse"] > 0


def test_monitor_sees_level_spread_and_movement() -> None:
    rng = np.random.default_rng(4)
    e = rng.normal(size=1200)
    level, spread, movement = e.copy(), e.copy(), e.copy()
    level[800:] += 3
    spread[800:] *= 4
    # Same level and same spread, but much smoother from row to row.
    smooth = np.convolve(rng.normal(size=419), np.ones(20), "valid") / np.sqrt(20)
    movement[800:] = smooth
    for x in (level, spread, movement):
        out = PyraMonitor().fit(x[:400]).update(x[400:])
        alarms = 400 + np.flatnonzero(out["alarm"])
        assert not ((alarms > 400) & (alarms < 800)).any()
        assert ((alarms >= 800) & (alarms < 880)).any()


def test_alarm_follows_from_the_score_and_the_cooldown() -> None:
    x = _live("cycle", 2)
    model = PyraMonitor().fit(x[:300])
    out = model.update(x[300:])
    alarms = np.flatnonzero(out["alarm"])
    assert len(alarms) and (out["alarm_score"][alarms] > 1).all()
    assert (np.diff(alarms) >= model.cooldown_).all()
    np.testing.assert_array_equal(
        out["alarm_score"], np.maximum(out["level_score"], out["activity_score"])
    )
    waiting = np.zeros(len(x) - 300, bool)
    for i in alarms:
        waiting[i : i + model.regime_delay_] = True
    np.testing.assert_array_equal(out["regime_pending"], waiting)


def test_flat_input_is_not_odd_and_raises_no_alarm() -> None:
    x = np.full((400, 2), 7.0)
    for model in (PyraDetect(), PyraDetect().fit(x[:200])):
        assert (model.score_offline(x) == 0).all()
    out = PyraMonitor().fit(x[:100], anomaly=True).update(x[100:])
    assert not out["alarm"].any() and not out["anomaly"].any()
    # A flat channel beside a live one does no harm.
    x[:, 0] = _machine()[:, 0]
    assert np.isfinite(PyraDetect().fit(x[:200]).score_offline(x)).all()


def test_single_odd_readings_leave_the_alarms_alone() -> None:
    x = _live("noise", 2)
    x[400, 1] = 12.0
    plain = PyraMonitor().fit(x[:300]).update(x[300:])
    both = PyraMonitor().fit(x[:300], anomaly=True).update(x[300:])
    assert both["anomaly"][100] and "anomaly" not in plain
    for key in plain:
        np.testing.assert_array_equal(plain[key], both[key])


# --------------------------------------------------------------------------- #
# Clear errors
# --------------------------------------------------------------------------- #
def test_models_say_what_is_wrong() -> None:
    x = _machine()
    hole = x.copy()
    hole[5, 0] = np.nan
    with pytest.raises(ValueError, match="at least 40 rows, got 39"):
        PyraDetect().score_offline(x[:39])
    with pytest.raises(ValueError, match="at least 40 rows, got 10"):
        PyraDetect().fit(x[:10])
    with pytest.raises(ValueError, match="at least 32 rows, got 31"):
        PyraMonitor().fit(x[:31])
    for call in (PyraDetect().fit, PyraDetect().score_offline, PyraMonitor().fit):
        with pytest.raises(ValueError, match="finite"):
            call(hole)
        with pytest.raises(ValueError, match="nonempty"):
            call(np.empty((0, 2)))
        with pytest.raises(ValueError, match="matrix"):
            call(np.zeros((50, 2, 2)))
    with pytest.raises(ValueError, match="Fitted on 2 channels, got 1"):
        PyraDetect().fit(x[:200]).score_offline(x[:, :1])
    with pytest.raises(ValueError, match="Fitted on 2 channels, got 1"):
        PyraMonitor().fit(x[:200]).update(x[200])
    with pytest.raises(RuntimeError, match="fit"):
        PyraMonitor().update(x)
    with pytest.raises(RuntimeError, match="score_offline"):
        PyraDetect().fit(x[:200]).explain(0)


def test_a_rejected_batch_does_not_disturb_the_stream() -> None:
    x = _live("noise", 2)
    expected = PyraMonitor().fit(x[:300]).update(x[300:])
    model = PyraMonitor().fit(x[:300])
    bad = x[300:310].copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        model.update(bad)
    got = model.update(x[300:])
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key])


# --------------------------------------------------------------------------- #
# On a panel
# --------------------------------------------------------------------------- #
def _panel() -> pl.DataFrame:
    a, b = _stream(), _live("noise", 2)
    frames = [
        pl.DataFrame(
            {
                "day": [date(2020, 1, 1) + timedelta(days=i) for i in range(len(x))],
                "unit": name,
                "load": x[:, 0],
                "heat": x[:, 1],
                "note": "ok",
            }
        )
        for name, x in (("a", a), ("b", b))
    ]
    return pl.concat(frames)


KEYS = {"entity": "unit", "time": "day"}


def test_detect_panel_is_the_model_for_each_entity() -> None:
    df = _panel()
    for normal in (None, 300):
        out = pyra_detect(df.sample(fraction=1, shuffle=True), normal=normal, **KEYS)
        assert out.drop("anomaly_score").equals(df.sort("unit", "day"))
        for (_, part), x in zip(
            out.group_by("unit", maintain_order=True),
            (_stream(), _live("noise", 2)),
            strict=True,
        ):
            model = PyraDetect() if normal is None else PyraDetect().fit(x[:normal])
            np.testing.assert_array_equal(
                part["anomaly_score"].to_numpy(), model.score_offline(x)
            )


@pytest.mark.parametrize("anomaly", [False, True])
def test_monitor_panel_is_the_model_for_each_entity(anomaly: bool) -> None:
    df = _panel()
    out = pyra_monitor(
        df.sample(fraction=1, shuffle=True), history=300, anomaly=anomaly, **KEYS
    )
    names = [*OUTPUTS, *(("anomaly", "anomaly_score") if anomaly else ())]
    assert out.drop(names).equals(df.sort("unit", "day"))
    assert out.columns[-len(names) :] == names
    assert out.schema["alarm"] == pl.Boolean and out.schema["regime"] == pl.Int64
    for (_, part), x in zip(
        out.group_by("unit", maintain_order=True),
        (_stream(), _live("noise", 2)),
        strict=True,
    ):
        assert part.head(300).select(names).null_count().row(0) == (300,) * len(names)
        found = PyraMonitor().fit(x[:300], anomaly=anomaly).update(x[300:])
        for name in names:
            np.testing.assert_array_equal(
                part[name].tail(-300).to_numpy(), found[name], err_msg=name
            )


@pytest.mark.parametrize("function", [pyra_detect, pyra_monitor])
def test_entities_do_not_affect_each_other(function) -> None:
    df = _panel()
    noisy = df.with_columns(
        pl.when(pl.col("unit") == "b")
        .then(-50.0)
        .otherwise(pl.col("load"))
        .alias("load")
    )
    one, two = (function(f, **KEYS).filter(pl.col("unit") == "a") for f in (df, noisy))
    assert one.equals(two)


def test_panel_monitor_is_point_in_time_and_panel_detect_is_not() -> None:
    df = _panel()
    cut = date(2020, 1, 1) + timedelta(days=640)
    past = pl.col("day") < cut
    later = df.with_columns(
        pl.when(past).then(pl.col(c)).otherwise(1e4).alias(c) for c in ("load", "heat")
    )
    full = pyra_monitor(df, anomaly=True, **KEYS).filter(past)
    assert full["alarm"].any()
    for other in (df.filter(past), later):
        assert pyra_monitor(other, anomaly=True, **KEYS).filter(past).equals(full)
    scores = [
        pyra_detect(f, normal=300, **KEYS).filter(past)["anomaly_score"].to_numpy()
        for f in (df, later)
    ]
    assert not np.allclose(*scores)


def test_a_date_ends_the_first_stretch_for_every_entity() -> None:
    df = _panel()
    last = date(2020, 1, 1) + timedelta(days=299)
    assert pyra_detect(df, normal=last, **KEYS).equals(
        pyra_detect(df, normal=300, **KEYS)
    )
    assert pyra_monitor(df, history=last, **KEYS).equals(
        pyra_monitor(df, history=300, **KEYS)
    )


def test_a_date_takes_in_the_whole_day_and_needs_a_clock_with_dates() -> None:
    hours = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(1000)]
    df = pl.DataFrame({"unit": "a", "day": hours, "load": _stream()[:, 0]})
    rows = pyra_monitor(df, history=120, **KEYS)
    for last in (date(2024, 1, 5), datetime(2024, 1, 5, 23)):
        assert pyra_monitor(df, history=last, **KEYS).equals(rows)
    df = df.with_columns(day=pl.int_range(pl.len()))
    with pytest.raises(TypeError, match="holds no dates"):
        pyra_detect(df, normal=date(2024, 1, 5), **KEYS)


def test_the_container_and_the_columns_you_ask_for() -> None:
    df = _panel()
    panel = pn.as_panel(df, entity="unit", time="day")
    for function, kw in ((pyra_detect, {"normal": 300}), (pyra_monitor, {})):
        plain = function(df, columns="load", **kw, **KEYS)
        lazy = function(df.lazy(), columns=["load"], **kw, **KEYS)
        framed = function(panel, columns=["load"], **kw)
        assert isinstance(lazy, pl.LazyFrame) and lazy.collect().equals(plain)
        assert isinstance(framed, pn.PanelFrame)
        assert (framed.entity_col, framed.time_col) == ("unit", "day")
        assert framed.collect().equals(plain)
        every = function(df, **kw, **KEYS)
        assert not every.equals(plain)
        assert every.equals(function(df, columns=["load", "heat"], **kw, **KEYS))


def test_short_entities_are_named_not_hidden() -> None:
    df = pl.concat([_panel(), _panel().head(35).with_columns(unit=pl.lit("new"))])
    with pytest.warns(UserWarning, match=r"1 of 3 entities .* no score: 'new'"):
        out = pyra_detect(df, **KEYS)
    assert out.filter(pl.col("unit") == "new")["anomaly_score"].null_count() == 35
    assert out.filter(pl.col("unit") != "new")["anomaly_score"].null_count() == 0
    with pytest.warns(UserWarning, match=r"1 of 3 entities .* no alarm: 'new'"):
        out = pyra_monitor(df, **KEYS)
    assert out.filter(pl.col("unit") == "new")["alarm"].null_count() == 35
    for function, kw in (
        (pyra_detect, {"normal": 5000}),
        (pyra_monitor, {"history": 5000}),
    ):
        with pytest.raises(ValueError, match="No entity has enough rows"):
            function(df, **kw, **KEYS)


def test_panel_functions_say_what_is_wrong() -> None:
    df = _panel()
    hole = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 7).then(None).otherwise("heat").alias("heat")
    )
    for function, name, least in (
        (pyra_detect, "normal", 40),
        (pyra_monitor, "history", 32),
    ):
        with pytest.raises(ValueError, match=r"\{'heat': 1\}.*pyra.impute"):
            function(hole, **KEYS)
        with pytest.raises(ValueError, match=f"`{name}` must be at least {least}"):
            function(df, **{name: least - 1}, **KEYS)
        for wrong in (True, 0.2, "2020-05-01"):
            with pytest.raises(TypeError, match=f"`{name}` is a number of rows or a"):
                function(df, **{name: wrong}, **KEYS)
        with pytest.raises(ValueError, match="already has"):
            function(function(df, **KEYS), columns="load", **KEYS)
        with pytest.raises(ValueError, match="one row per time"):
            function(pl.concat([df, df.head(1)]), **KEYS)
        with pytest.raises(ValueError, match="no rows"):
            function(df.head(0), **KEYS)
        with pytest.raises(ValueError, match="not in the panel"):
            function(df, columns="lod", **KEYS)
