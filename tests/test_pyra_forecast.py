"""PyraForecast: the reference numbers, no lookahead, the pool, dates and errors."""

from __future__ import annotations

import sys
import warnings
from datetime import date, datetime

import numpy as np
import polars as pl
import pytest

from nogpu import PanelFrame
from nogpu.pyra._forecast import PyraForecast
from nogpu.pyra._forecast import forecast as pyra_forecast
from nogpu.pyra._forecast._members import _lfilter
from nogpu.pyra._forecast._plan import make_plan, next_cycle
from nogpu.pyra._forecast._ranges import _ranks, _special

pytestmark = pytest.mark.filterwarnings("error")


def _noise(n: int, seed: int) -> np.ndarray:
    """Whole-number random steps, so that every machine sees the same series."""
    out, state = np.empty(n), seed
    for i in range(n):
        state = (1103515245 * state + 12345) % 2**31
        out[i] = state / 2**31 - 0.5
    return out


def _series(season: int, rows: int, count: int = 5) -> list[np.ndarray]:
    out = []
    for i in range(count):
        n = rows + 7 * i
        t = np.arange(n)
        wave = 8 * np.sin(2 * np.pi * t / season) if season > 1 else 0 * t
        walk = np.cumsum(3 * _noise(n, i + 1) + 0.3)
        out.append(100 + 20 * i + walk + wave + 2 * _noise(n, i + 50))
    return out


def _signed() -> list[np.ndarray]:
    counts = np.round(np.maximum(6 * _noise(50, 9), 0))
    return [x - 130 for x in _series(1, 40)] + [counts]


def _panel(series: list[np.ndarray], start: int = 0) -> pl.DataFrame:
    return pl.concat(
        pl.DataFrame({"id": f"s{i}", "t": np.arange(len(x)) + start, "y": x})
        for i, x in enumerate(series)
    )


# The first and last step of the first and last series, and the 5th and 95th
# percentile of the first series' total. Made once with the research prototype this
# model was brought over from, on NumPy 2.6 and SciPy 1.18, not with this module.
GOLDEN = {
    "yearly": (
        (6, 1, _series(1, 30), None),
        [[110.1786873, 111.0255869], [202.4082748, 203.1652637]],
        [[108.2014521, 105.7885814], [200.9499306, 199.1373928]],
        [[111.5976136, 114.8818053], [203.4451652, 206.060516]],
        [638.6963016, 683.3911639],
    ),
    "monthly": (
        (18, 12, _series(12, 70), None),
        [[118.898472, 136.8719074], [212.2996243, 201.9522292]],
        [[117.1143736, 128.7379506], [210.9647871, 198.6741221]],
        [[120.3951052, 143.9887943], [213.410408, 204.705279]],
        [2231.781041, 2345.092866],
    ),
    "another pair": (
        (10, 7, _series(7, 60), None),
        [[121.8276232, 122.29927], [202.8438487, 202.0435156]],
        [[120.7695322, 119.4778652], [201.5050327, 198.6985093]],
        [[122.7838425, 124.8846064], [204.0513577, 205.0893979]],
        [1234.260766, 1268.652576],
    ),
    "zeros and negatives": (
        (5, 1, _signed(), None),
        [[-12.47087327, -12.25676875], [0.05438314328, 0.9539689912]],
        [[-14.16765668, -14.72548082], [0.0, 0.0]],
        [[-9.656687482, -8.162307188], [1.74580779, 3.146058923]],
        [-71.95626081, -46.35030055],
    ),
    "different ends": (
        (6, 4, _series(4, 40), [60, 57, 60, 52, 55]),
        [[118.027875, 128.6939526], [205.275428, 215.0887991]],
        [[116.6753553, 125.3723509], [204.3765534, 212.4164136]],
        [[120.4735199, 134.8237341], [206.1057095, 217.5765538]],
        [712.7913721, 742.3725055],
    ),
}


@pytest.mark.parametrize("case", GOLDEN)
def test_reference_numbers(case: str) -> None:
    (h, season, series, ends), mean, lower, upper, total = GOLDEN[case]
    model = PyraForecast().fit(series, h, season, ends=ends)
    out = model.forecast()
    for name, want in (("mean", mean), ("lower", lower), ("upper", upper)):
        got = out[name][[0, -1]][:, [0, -1]]
        np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-9, err_msg=name)
    got = model.percentiles(total=True)[0, [4, 94]]
    np.testing.assert_allclose(got, total, rtol=1e-7)


def _without_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("scipy", "scipy.signal", "scipy.stats", "scipy.special"):
        monkeypatch.setitem(sys.modules, name, None)


def test_core_filter_and_distributions_match_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal = pytest.importorskip("scipy.signal")
    stats = pytest.importorskip("scipy.stats")
    special = pytest.importorskip("scipy.special")
    x = np.random.default_rng(9).normal(size=(4, 67, 3))
    tied = np.array([3.0, 2.0, 2.0, -2.0, -2.0, 2.0])
    p = np.arange(1, 100) / 100.0
    want = signal.lfilter([1.0], [1.0, -0.8], x, axis=1)
    ranks = stats.rankdata(tied, method="average")
    q, cdf = special.ndtri(p), special.ndtr(x)
    _without_scipy(monkeypatch)
    np.testing.assert_array_equal(_lfilter(0.8, x), want)
    np.testing.assert_array_equal(_ranks(tied), ranks)
    np.testing.assert_allclose(_special().ndtri(p), q, rtol=0, atol=2e-15)
    np.testing.assert_allclose(_special().ndtr(x), cdf, rtol=0, atol=5e-16)


@pytest.mark.parametrize("count", [1, 12])
def test_forecast_with_and_without_scipy(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("scipy")
    series = _series(4, 50, count=count)
    reference = PyraForecast().fit(series, 6, season=4)
    expected = reference.forecast()
    total = reference.percentiles(total=True)
    _without_scipy(monkeypatch)
    core = PyraForecast().fit(series, 6, season=4)
    out = core.forecast()
    np.testing.assert_array_equal(out["mean"], expected["mean"])
    for name in ("lower", "upper"):
        np.testing.assert_allclose(out[name], expected[name], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(core.percentiles(total=True), total, rtol=1e-13)
    paths = core.sample_paths(20, seed=42)
    assert np.isfinite(paths).all()
    np.testing.assert_array_equal(paths, core.sample_paths(20, seed=42))


# What a forecast may depend on -------------------------------------------------


def test_later_values_of_others_do_not_move_a_forecast() -> None:
    """s0 and s1 end at step 60; what happens to the others after that is hidden."""
    series = [x[:61] if i < 2 else x for i, x in enumerate(_series(4, 80))]
    panel = _panel(series)
    kwargs = {"horizon": 8, "column": "y", "season": 4}
    early = pl.col("id").is_in(["s0", "s1"])
    base = pyra_forecast(panel, **kwargs)
    for change in (pl.col("y") * 9 + 50, -pl.col("y"), pl.lit(0.0), pl.col("t") ** 3.0):
        later = pl.when(pl.col("t") > 60).then(change).otherwise(pl.col("y"))
        moved = pyra_forecast(panel.with_columns(later.alias("y")), **kwargs)
        assert moved.filter(early).equals(base.filter(early))
        assert not moved.filter(~early).equals(base.filter(~early))


def test_a_flat_start_is_not_judged_by_what_came_later() -> None:
    """Another entity that is flat until step 40 and jumps after it."""
    quiet = np.r_[np.full(41, 5.0), np.full(9, 5.0)]
    jump = np.r_[np.full(41, 5.0), np.full(9, 50.0)]
    others = [x[:41] for x in _series(1, 60, 3)]
    a, b = (
        pyra_forecast(_panel([*others, x]), horizon=3, column="y").filter(
            pl.col("id") != "s3"
        )
        for x in (quiet, jump)
    )
    assert a.equals(b)


def test_forecast_uses_only_the_rows_given() -> None:
    """A backtest cut at a date sees the same whatever came after, call after call."""
    panel = _panel(_series(12, 70))
    kwargs = {"horizon": 6, "column": "y", "season": 12}
    cut = panel.filter(pl.col("t") < 60)
    first = pyra_forecast(cut, **kwargs)
    pyra_forecast(panel, **kwargs)
    wild = panel.with_columns(y=pl.when(pl.col("t") < 60).then("y").otherwise(1e6))
    assert pyra_forecast(wild.filter(pl.col("t") < 60), **kwargs).equals(first)


def test_series_learn_from_each_others_past() -> None:
    """Pooling is by design and documented. One series alone has nothing to pool."""
    series = _series(1, 40)
    changed = [series[0], *(x[::-1].copy() for x in series[1:])]
    a, b = (PyraForecast().fit(xs, 5).forecast() for xs in (series, changed))
    assert not np.array_equal(a["lower"][0], b["lower"][0])
    np.testing.assert_allclose(a["mean"][0], b["mean"][0], rtol=0.05)


def test_the_order_of_the_panel_does_not_matter() -> None:
    series = _series(12, 60)
    ends = np.array([80, 78, 80, 75, 79])
    order = np.array([3, 0, 4, 2, 1])
    for e in (None, ends):
        a = PyraForecast().fit(series, 18, 12, ends=e).forecast()
        moved = [series[i] for i in order]
        b = PyraForecast().fit(moved, 18, 12, ends=None if e is None else e[order])
        for name, values in b.forecast().items():
            assert np.array_equal(a[name][order], values)


# Moving on without a new fit -----------------------------------------------------


@pytest.mark.parametrize(("h", "season"), [(18, 12), (6, 1), (8, 4), (10, 7), (14, 1)])
def test_update_in_one_go_or_step_by_step(h: int, season: int) -> None:
    series = [*_series(season, 90), *_signed()]
    known = [x[:-9] for x in series]
    new = [x[len(x) - 9 : len(x) - 9 + i % 10] for i, x in enumerate(series)]
    whole = PyraForecast().fit(known, h, season).update(new).forecast()
    model = PyraForecast().fit(known, h, season)
    before = model.forecast()
    kept = {k: v.copy() for k, v in before.items()}
    for i in range(9):
        model.update([x[i : i + 1] for x in new])
    after = model.forecast()
    for name in whole:
        assert np.array_equal(whole[name], after[name])
        assert np.array_equal(before[name], kept[name])  # no revision
        assert np.array_equal(after[name][0], before[name][0])  # nothing new here
        assert not np.array_equal(after[name][4], before[name][4])


def test_update_follows_a_line() -> None:
    model = PyraForecast().fit([np.arange(1.0, 61.0)], 5)
    model.update([np.arange(61.0, 71.0)])
    np.testing.assert_allclose(model.forecast()["mean"][0], np.arange(71.0, 76.0), 0.01)


# Does it forecast ----------------------------------------------------------------


def test_season_and_trend_carry_on() -> None:
    t = np.arange(108)
    x = 200 + t + 20 * np.sin(2 * np.pi * t / 12)
    out = PyraForecast().fit([x[:96]], 12, 12).forecast()
    assert np.abs(out["mean"][0] - x[96:]).max() < 2
    assert (out["lower"] <= out["mean"]).all() and (out["mean"] <= out["upper"]).all()


def test_the_range_holds_about_as_often_as_it_says() -> None:
    rng = np.random.default_rng(0)
    walks = 100 + np.cumsum(rng.normal(0, 1, (400, 70)), axis=1)
    out = PyraForecast().fit(walks[:, :60], 10).forecast()
    held = (out["lower"] <= walks[:, 60:]) & (walks[:, 60:] <= out["upper"])
    assert 0.70 < held.mean() < 0.90


def test_a_longer_cycle_is_found() -> None:
    t = np.arange(168 * 5)
    x = 50 + 9 * np.sin(2 * np.pi * t / 24) + 9 * np.sin(2 * np.pi * t / 168)
    x = x + _noise(len(t), 3)
    assert next_cycle([x], 24) == 168
    assert next_cycle([50 + _noise(len(t), 4)], 400) is None
    assert make_plan([x], 12, 24, None).extra == (24, 168)


def test_competition_settings_need_the_exact_pair() -> None:
    """Horizon 8 alone must not cut a long season out of the history."""
    x = _series(168, 1200, 1)
    assert make_plan(x, 8, 4, None).keep == 160
    assert make_plan(x, 8, 168, None).keep == 2000
    t = np.arange(1208)
    wave = 200 + 30 * np.sin(2 * np.pi * t / 168) + 2 * _noise(len(t), 5)
    out = PyraForecast().fit([wave[:1200]], 8, 168).forecast()["mean"][0]
    assert np.abs(out - wave[1200:]).mean() < 3


# Parts, percentiles and paths ------------------------------------------------------


@pytest.mark.parametrize(("h", "season"), [(18, 12), (6, 1), (8, 4), (9, 5)])
def test_explain_adds_up(h: int, season: int) -> None:
    series = [*_series(season, 100), np.full(60, 3.0), np.zeros(60)]
    model = PyraForecast().fit(series, h, season).update([x[-2:] for x in series])
    out = model.forecast()
    for i in range(len(series)):
        parts = model.explain(i)
        weights = np.stack(list(parts["weights"].values()))
        members = np.stack(list(parts["members"].values()))
        assert (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(0), 1)
        total = (weights * members).sum(0) + parts["guard"]
        np.testing.assert_allclose(total, out["mean"][i], atol=1e-9)
    assert parts["box_cox"] is None
    with pytest.raises(IndexError):
        model.explain(len(series))


def test_percentiles_total_and_paths_agree() -> None:
    model = PyraForecast().fit([*_series(1, 60), *_signed()], 7)
    out, steps = model.forecast(), model.percentiles()
    assert steps.shape == (11, 99, 7)
    assert (np.diff(steps, axis=1) >= 0).all()
    assert np.array_equal(steps[:, 9], out["lower"])
    assert np.array_equal(steps[:, 89], out["upper"])
    paths = model.sample_paths(4000, seed=1)
    assert np.array_equal(paths, model.sample_paths(4000, seed=1))
    assert not np.array_equal(paths, model.sample_paths(4000, seed=2))
    width = out["upper"] - out["lower"]
    drawn = np.quantile(paths, [0.1, 0.9], axis=1)
    assert (np.abs(drawn[0] - out["lower"]) < 0.15 * width).all()
    assert (np.abs(drawn[1] - out["upper"]) < 0.15 * width).all()
    total = model.percentiles(total=True)
    assert total.shape == (11, 99)
    # Steps do not all miss in the same direction, so the sum is a little surer.
    spread = total[:, 89] - total[:, 9]
    assert (spread <= width.sum(1) * (1 + 1e-9)).all() and (spread > 0).all()


# Awkward series ----------------------------------------------------------------------


def test_constant_zero_and_very_short_series() -> None:
    series = [np.full(40, 7.0), np.zeros(40), np.array([1.0, 2.0, 3.0, 5.0])]
    for xs in (series, *([x] for x in series)):
        out = PyraForecast().fit(xs, 6, 4).forecast()
        assert all(np.isfinite(v).all() for v in out.values())
    out = PyraForecast().fit(series, 6).forecast()
    np.testing.assert_allclose(out["mean"][0], 7)
    np.testing.assert_allclose(out["mean"][1], 0, atol=1e-12)
    assert (out["lower"][1] >= 0).all()


def test_flat_then_a_jump_keeps_a_sane_range() -> None:
    """A rate that never moved and then did: no step size to scale the surprise by."""
    jump = np.r_[np.ones(50), np.full(10, 2.0)]
    out = PyraForecast().fit([jump], 6).forecast()
    assert (out["lower"] > 1).all() and (out["upper"] < 4).all()
    calm = _series(1, 60)
    alone = PyraForecast().fit(calm, 6).forecast()
    among = PyraForecast().fit([*calm, jump], 6).forecast()
    width, wide = alone["upper"] - alone["lower"], among["upper"] - among["lower"]
    assert (wide[:5] < 1.5 * width).all()


def test_ranges_too_wide_to_compute_are_an_error() -> None:
    nearly_flat = np.r_[100 + 1e-9 * _noise(54, 1), np.full(6, 200.0)]
    panel = _panel([nearly_flat])
    with pytest.raises(ValueError, match="too wide to compute.*'s0'"):
        pyra_forecast(panel, horizon=18, column="y", season=12)


# The panel function ------------------------------------------------------------------


def test_panel_matches_the_class_and_every_container() -> None:
    series = _series(4, 40)
    panel = _panel(series)
    out = pyra_forecast(panel, horizon=8, column="y", season=4)
    assert out.columns == ["id", "horizon", "t", "mean", "lower", "upper"]
    assert out["id"].to_list() == [f"s{i}" for i in range(5) for _ in range(8)]
    assert out["horizon"].to_list() == list(range(1, 9)) * 5
    last = np.repeat([len(x) - 1 for x in series], 8)
    assert np.array_equal(out["t"] - out["horizon"], last)
    ends = [len(x) for x in series]
    want = PyraForecast().fit(series, 8, 4, ends=ends).forecast()
    for name, values in want.items():
        assert np.array_equal(out[name].to_numpy(), values.ravel())
    shuffled = panel.sample(fraction=1, shuffle=True, seed=3).select("y", "t", "id")
    keys = {"entity": "id", "time": "t"}
    for other in (
        panel.lazy(),
        PanelFrame(panel, entity="id", time="t"),
        panel.with_columns(note=pl.lit("x")),
    ):
        got = pyra_forecast(other, horizon=8, column="y", season=4)
        assert got.equals(out)
    got = pyra_forecast(shuffled, horizon=8, column="y", season=4, **keys)
    assert got.equals(out)


def _dates(start: date, end: date, step: str) -> pl.Series:
    return pl.date_range(start, end, step, eager=True)


_DAYS = _dates(date(2024, 1, 1), date(2024, 3, 20), "1d")
_MONTHS = _dates(date(2022, 1, 1), date(2024, 12, 1), "1mo")
_LONDON = {"time_zone": "Europe/London", "eager": True}
CLOCKS = {
    "whole numbers": (pl.Series(range(0, 200, 5)), [200, 205]),
    "days": (_DAYS, [date(2024, 3, 21), date(2024, 3, 22)]),
    "weekdays": (
        _DAYS.filter(_DAYS.dt.weekday() <= 5)[:-3],
        [date(2024, 3, 18), date(2024, 3, 19)],
    ),
    "months": (_MONTHS, [date(2025, 1, 1), date(2025, 2, 1)]),
    "month ends": (_MONTHS.dt.month_end(), [date(2025, 1, 31), date(2025, 2, 28)]),
    "years": (
        _dates(date(2017, 1, 1), date(2024, 1, 1), "1y"),
        [date(2025, 1, 1), date(2026, 1, 1)],
    ),
    "hours": (
        pl.datetime_range(
            datetime(2024, 1, 1), datetime(2024, 1, 2, 23), "1h", eager=True
        ),
        [datetime(2024, 1, 3), datetime(2024, 1, 3, 1)],
    ),
}


@pytest.mark.parametrize("clock", CLOCKS)
def test_future_times(clock: str) -> None:
    times, want = CLOCKS[clock]
    y = _noise(len(times), 1) + 50
    whole = pl.DataFrame({"id": "a", "when": times, "y": y})
    panel = pl.concat([whole, whole[:-2].with_columns(id=pl.lit("b"))])
    out = pyra_forecast(panel, horizon=2, column="y")
    assert out["when"].dtype == times.dtype
    assert out["when"].to_list() == [*want, *times[-2:]]


def test_future_days_keep_the_local_hour() -> None:
    times = pl.datetime_range(datetime(2024, 3, 1), datetime(2024, 4, 9), **_LONDON)
    one = pl.DataFrame({"id": "a", "when": times, "y": _noise(40, 2)})
    panel = pl.concat([one, one.with_columns(id=pl.lit("b"))])
    out = pyra_forecast(panel, horizon=3, column="y")["when"]
    assert out.dt.day().to_list() == [10, 11, 12] * 2
    assert out.dt.hour().to_list() == [0] * 6


def test_irregular_times_give_nulls_and_say_so() -> None:
    one = pl.DataFrame({"id": "a", "t": [0, 1, 2, 3, 5, 6, 9], "y": _noise(7, 1)})
    panel = pl.concat([one, one.with_columns(id=pl.lit("b"))])
    with pytest.warns(UserWarning, match="no regular step"):
        out = pyra_forecast(panel, horizon=2, column="y")
    assert out["t"].to_list() == [None] * 4 and out["t"].dtype == pl.Int64
    assert out["mean"].is_finite().all()


# Errors ----------------------------------------------------------------------------------


def test_the_panel_function_refuses_bad_input() -> None:
    panel = _panel(_series(1, 30, 2))

    def fails(match: str, data: pl.DataFrame = panel, **kwargs: object) -> None:
        with pytest.raises(ValueError, match=match):
            pyra_forecast(data, **{"horizon": 3, "column": "y", **kwargs})

    hole = pl.when((pl.col("id") == "s1") & (pl.col("t") == 4))
    fails(
        "missing or infinite values for 's1'",
        panel.with_columns(hole.then(None).otherwise("y").alias("y")),
    )
    fails(
        "missing or infinite",
        panel.with_columns(hole.then(np.inf).otherwise("y").alias("y")),
    )
    fails("no rows", panel.head(0))
    fails("at least 4 rows. Too few for 's0', 's1'", panel.filter(pl.col("t") < 3))
    fails("one row per time", pl.concat([panel, panel]))
    fails(
        "must not be missing",
        panel.with_columns(hole.then(None).otherwise("t").alias("t")),
    )
    fails("must be numeric", panel.with_columns(pl.col("y").cast(pl.String)))
    fails("Rename the key columns", panel.rename({"t": "horizon"}))
    fails("not in the panel", column="z")
    fails("name of one column", column=["y"])
    fails("horizon", horizon=0)
    fails("horizon", horizon=2.5)
    fails("season", season=0)


def test_the_class_refuses_bad_input() -> None:
    x = np.arange(20.0)
    for series, match in (
        ([], "no series"),
        ([x, np.arange(3.0)], r"at least 4 values. Too short: \[1\]"),
        ([np.array([1, np.nan, 2, 3])], r"series\[0\] has missing"),
        (x, "one-dimensional"),
    ):
        with pytest.raises(ValueError, match=match):
            PyraForecast().fit(series, 3)
    for ends in ([1, 2], [1.5]):
        with pytest.raises(ValueError, match="ends"):
            PyraForecast().fit([x], 3, ends=ends)
    with pytest.raises(RuntimeError, match="fit"):
        PyraForecast().forecast()
    model = PyraForecast().fit([x], 3)
    with pytest.raises(ValueError, match="one array per series"):
        model.update([x, x])
    with pytest.raises(ValueError, match="missing"):
        model.update([[np.nan]])


def test_inputs_are_left_alone() -> None:
    x = _series(1, 40, 1)[0].astype(np.float32)
    x.setflags(write=False)
    kept = x.copy()
    PyraForecast().fit([x], 3).update([x[:3]]).forecast()
    assert np.array_equal(x, kept)


def test_a_lone_entity_gets_a_warning_about_its_range() -> None:
    panel = _panel([np.arange(40.0) % 7])
    with pytest.warns(UserWarning, match="too close together"):
        pyra_forecast(panel, horizon=3, column="y")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pyra_forecast(_panel([np.arange(40.0) % 7] * 2), horizon=3, column="y")
