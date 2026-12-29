"""PyraBoost: the same numbers as the original, and never a later row in a forecast."""

from __future__ import annotations

import datetime as dt
import decimal
import pickle
from typing import Any

import numpy as np
import polars as pl
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("catboost")

import panelary as pn  # noqa: E402
from panelary.pyra import PyraBoost  # noqa: E402
from panelary.pyra._boost._confidence import (  # noqa: E402
    inverse_temperature,
    partitions,
)
from panelary.pyra._boost._history import pooled_weights  # noqa: E402
from panelary.pyra._boost._input import series  # noqa: E402
from panelary.pyra._boost._onestep import (  # noqa: E402
    level_and_change,
    paired,
    pooled_change,
)
from panelary.pyra._boost._start import leave_one_out  # noqa: E402
from panelary.pyra._boost._trajectory import simplex_three  # noqa: E402

KEYS: dict[str, Any] = {
    "entity": "shop",
    "time": "day",
    "target": "later",
    "known_at": "known",
}


def table(kind: str = "number") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(170, 3))
    signal = 2 * x[:, 0] + np.sin(2 * x[:, 1]) + 0.3 * x[:, 0] * x[:, 2]
    y = signal + 0.2 * rng.normal(size=len(x))
    if kind != "number":
        y = np.digitize(y, [0.0] if kind == "two" else [-1.0, 1.0])
    return x[:165], y[:165], x[165:]


def walks(delay: int = 1, entities: int = 6, steps: int = 54) -> pl.DataFrame:
    """Random walks. The outcome is the reading ``delay`` steps later."""
    z = np.random.default_rng(37).normal(size=(entities, steps + delay)).cumsum(axis=1)
    shop = np.repeat(np.arange(entities), steps)
    day = np.tile(np.arange(steps), entities)
    return pl.DataFrame(
        {
            "shop": shop,
            "day": day,
            "now": z[shop, day],
            "before": z[shop, np.maximum(day - 1, 0)],
            "later": z[shop, day + delay],
            "known": day + delay,
        }
    )


def seasons(shock: float = 0.0) -> pl.DataFrame:
    """Monthly levels that repeat every twelve steps, reported two steps later."""
    rng = np.random.default_rng(922)
    day, shop = np.arange(88), np.arange(6)[:, None]
    z = 200 + 2 * shop + 0.1 * day + 18 * np.sin(2 * np.pi * day / 12)
    z = z + rng.normal(size=z.shape)
    z[:, 36] -= shock
    z = z * (1 + shop)
    t, g = np.tile(np.arange(12, 84), 6), np.repeat(np.arange(6), 72)
    return pl.DataFrame(
        {
            "shop": g,
            "day": t,
            "now": z[g, t],
            "before": z[g, t - 1],
            "usual": z[g, t - 10],
            "later": z[g, t + 2],
            "known": t + 2,
        }
    )


# name: (panel, features, cutoff, options)
PANELS: dict[str, tuple[Any, list[str], int, dict[str, Any]]] = {
    "paired": (walks, ["now"], 45, {}),
    "recent": (lambda: walks(2), ["now", "before"], 45, {}),
    "calendar": (seasons, ["now", "before", "usual"], 72, {}),
    "robust_calendar": (
        lambda: seasons(180.0),
        ["now", "before", "usual"],
        72,
        {"stabilize": "robust_calendar"},
    ),
    "discount": (
        lambda: walks(3),
        ["now"],
        45,
        {"stabilize": "discount", "iterations": 20},
    ),
    "pooled": (
        lambda: walks(3),
        ["now"],
        45,
        {"stabilize": "pooled", "iterations": 20},
    ),
    "adaptive": (
        lambda: walks(3),
        ["now", "before"],
        45,
        {"stabilize": "adaptive"},
    ),
    "trajectory": (
        lambda: walks(3),
        ["now", "before"],
        45,
        {"stabilize": "trajectory"},
    ),
    "changes": (
        lambda: walks(3),
        ["now", "before"],
        45,
        {"combination": "auto"},
    ),
    "validated": (
        lambda: walks(3),
        ["now", "before"],
        45,
        {"combination": "validated"},
    ),
}

# Predictions of the original implementation, version 0.22.0, on the inputs above:
# CatBoost 1.2.10, one thread, macOS on Arm. The five numbers are the rows after
# the training rows of a table, or the first five entities at the cutoff of a
# panel. For classes they are the probability of the first class.
GOLDEN = {
    "number": [-2.1222793, 1.0951601, -4.3534317, 0.7296451, -4.5313930],
    "two": [0.9973889, 0.0098573, 0.9969428, 0.0141370, 0.9974603],
    "three": [0.9817378, 0.0088184, 0.9939641, 0.0074072, 0.9932094],
    "paired": [-2.2409997, -6.7280784, 3.7311412, -10.4562700, 0.3669491],
    "recent": [-2.6280311, -7.2493019, 4.9596039, -13.1242449, -3.0986299],
    "calendar": [223.2117290, 451.0610886, 681.6184516, 914.9627673, 1139.5170370],
    "robust_calendar": [
        219.2351323,
        445.0714617,
        667.7848229,
        899.8607921,
        1126.0156538,
    ],
    "discount": [-2.6596720, -6.5478149, 4.1460680, -9.3711903, -1.8352114],
    "pooled": [-2.6615556, -6.3083834, 3.9380809, -9.0213619, -1.8968272],
    "adaptive": [-2.8387434, -6.6441275, 4.3170953, -9.6104995, -1.7475700],
    "trajectory": [-2.7668342, -6.5844407, 4.3431573, -9.4489243, -1.6993876],
    "changes": [-2.7054164, -6.6615026, 4.4649717, -9.7560635, -1.6955621],
    "validated": [-2.4156923, -6.5838330, 4.3580420, -9.3022916, -1.5828686],
}


def fit_panel(name: str, frame: Any = None, **changes: Any) -> PyraBoost:
    make, features, cutoff, options = PANELS[name]
    keys = {"features": features, "as_of": cutoff, **KEYS, **changes}
    return PyraBoost(**options).fit(make() if frame is None else frame, **keys)


def to_pandas(frame: pl.DataFrame) -> Any:
    """As pandas without pyarrow, which PyraBoost does not need either."""
    return pd.DataFrame(frame.to_dict(as_series=False))


def at(frame: pl.DataFrame, day: Any) -> pl.DataFrame:
    return frame.filter(pl.col("day") == day)


# ----- the same numbers as the original ------------------------------------------


@pytest.mark.parametrize("kind", ["number", "two", "three"])
def test_table_matches_the_original(kind: str) -> None:
    x, y, query = table(kind)
    model = PyraBoost().fit(x, y)
    out = model.predict(query)
    if kind != "number":
        chance = model.predict_proba(query)
        np.testing.assert_allclose(chance.sum(axis=1), 1)
        np.testing.assert_array_equal(out, chance.argmax(axis=1))
        out = chance[:, 0]
    np.testing.assert_allclose(out, GOLDEN[kind], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", PANELS)
def test_panel_matches_the_original_and_ignores_what_came_later(name: str) -> None:
    make, features, cutoff, _ = PANELS[name]
    frame = make()
    query = at(frame, cutoff).drop("later", "known")
    model = fit_panel(name, frame)
    expected = model.predict(query)
    np.testing.assert_allclose(expected[:5], GOLDEN[name], rtol=1e-3, atol=1e-3)

    # Nonsense in every later row and in every pending outcome, in another order.
    pending = pl.col("known") > cutoff
    altered = frame.with_columns(
        later=pl.when(pending).then(1e12).otherwise("later"),
        **{
            c: pl.when(pl.col("day") >= cutoff).then(-1e12).otherwise(c)
            for c in features
        },
    ).sample(fraction=1, shuffle=True, seed=3)
    # The same panel as it stood at the cutoff.
    then = frame.filter(~pending)
    for other in (altered, then):
        again = fit_panel(name, other)
        assert again.info_ == model.info_
        np.testing.assert_array_equal(again.predict(query), expected)


def test_the_options_reach_the_model_they_name() -> None:
    found = {name: fit_panel(name).info_ for name in PANELS if name != "changes"}
    for name in ("paired", "recent", "robust_calendar", "discount", "pooled"):
        assert found[name]["effective_stabilize"] == name
    assert found["calendar"]["effective_stabilize"] == "calendar"
    assert found["adaptive"]["schedule"] == "adaptive panel"
    assert found["trajectory"]["schedule"] == "trajectory panel"
    assert found["validated"]["effective_combination"] == "validated"


# ----- time ----------------------------------------------------------------------


def delayed() -> pl.DataFrame:
    """Outcomes that arrive one step later, or four."""
    rng = np.random.default_rng(38)
    day = np.tile(np.arange(60), 6)
    x = rng.normal(size=len(day))
    return pl.DataFrame(
        {
            "shop": np.repeat(list("ABCDEF"), 60),
            "day": day,
            "x": x,
            "later": 2 * x + rng.normal(size=len(day)),
            "known": day + np.where(day % 2, 4, 1),
            "ready": day,
        }
    )


def fit_delayed(frame: Any, **changes: Any) -> PyraBoost:
    keys = {"features": ["x"], "as_of": 40, "available_at": "ready", **KEYS, **changes}
    return PyraBoost(iterations=10).fit(frame, **keys)


def test_history_follows_the_release_clock_not_the_row_order() -> None:
    frame = delayed()
    rows = to_pandas(frame)
    model = fit_delayed(frame)
    assert model.panel_ is not None
    built = model.panel_._features(rows)
    trained = rows[(rows.day < 40) & (rows.known <= 40)]
    for i in (13, 27, 60 + 14, 60 + 33, 300 + 39):
        row = rows.loc[i]
        released = trained[trained.known <= row.day]
        own = released[released.shop == row.shop].sort_values("known", kind="stable")
        prior = released.later.mean()
        assert built["__pyra_prior"][i] == pytest.approx(prior)
        assert built["__pyra_last"][i] == own.later.iloc[-1]
        assert built["__pyra_support"][i] == pytest.approx(np.log1p(len(own)))
        mean = (own.later.sum() + 5 * prior) / (len(own) + 5)
        assert built["__pyra_mean"][i] == pytest.approx(mean)


def test_other_entities_do_not_enter_the_own_history() -> None:
    frame = delayed()
    changed = frame.with_columns(
        later=pl.when(pl.col("shop") == "A")
        .then(pl.col("later") * 50)
        .otherwise("later")
    )
    own = ["__pyra_last", "__pyra_support"]
    a, b = (fit_delayed(f).panel_ for f in (frame, changed))
    assert a is not None and b is not None
    rows = to_pandas(frame.filter(pl.col("shop") != "A", pl.col("day") > 10))
    pd.testing.assert_frame_equal(a._features(rows)[own], b._features(rows)[own])


def test_a_fitted_model_refuses_earlier_rows_and_unready_features() -> None:
    frame = delayed()
    model = fit_delayed(frame)
    assert np.isfinite(model.predict(at(frame, 40))).all()
    with pytest.raises(ValueError, match="before its training cutoff"):
        model.predict(at(frame, 39))
    late = frame.with_columns(ready=pl.col("day") + 1)
    with pytest.raises(ValueError, match="available by"):
        model.predict(at(late, 41))
    with pytest.raises(ValueError, match="available by"):
        fit_delayed(late)
    with pytest.raises(ValueError, match="after the decision"):
        fit_delayed(frame.with_columns(known=pl.col("day")))


def test_a_prediction_does_not_depend_on_the_rows_beside_it() -> None:
    frame = delayed().with_columns(kind=pl.col("shop").replace("A", "z"))
    model = fit_delayed(frame, features=["x", "kind"])
    query = at(frame, 41)
    together = model.predict(query)
    alone = [model.predict(query[i])[0] for i in range(query.height)]
    np.testing.assert_array_equal(together, alone)
    np.testing.assert_array_equal(model.predict(query.reverse())[::-1], together)
    with_strangers = pl.concat(
        [query, query.with_columns(shop=pl.lit("new ") + pl.col("shop"))]
    )
    out = model.predict(with_strangers)
    np.testing.assert_array_equal(out[: query.height], together)
    assert np.isfinite(out).all()


def test_the_paired_forecast_is_used_only_where_it_applies() -> None:
    frame = walks()
    query = at(frame, 45)
    keys = {"features": ["now"], "as_of": 45, **KEYS}
    model = PyraBoost().fit(frame, **keys)
    plain = PyraBoost(stabilize="none").fit(frame, **keys)
    assert (model.predict(query) != plain.predict(query)).all()
    for other in (
        query.with_columns(shop=pl.col("shop") + 100),
        query.with_columns(day=pl.lit(50)),
        query.with_columns(now=pl.col("now") + 0.1),
    ):
        np.testing.assert_array_equal(model.predict(other), plain.predict(other))
    # One missing row, and the panel no longer has a common clock.
    gap = PyraBoost().fit(frame[1:], **keys)
    assert gap.info_["effective_stabilize"] == "none"


@pytest.mark.parametrize("classes", [2, 3])
def test_dated_classes_ignore_pending_labels(classes: int) -> None:
    edges = [0.0] if classes == 2 else [-1.0, 1.0]
    names = np.array(["low", "mid", "top"])
    frame = delayed().with_columns(
        later=pl.col("later").map_batches(
            lambda s: pl.Series(names[np.digitize(s, edges)]), return_dtype=pl.String
        )
    )
    query = at(frame, 40)
    model = fit_delayed(frame)
    assert model.info_["calibration_folds"] == 0, "no random folds on a panel"
    assert list(model.classes_) == list(names[:classes])
    changed = frame.with_columns(
        later=pl.when(pl.col("known") > 40).then(pl.lit("new")).otherwise("later")
    )
    again = fit_delayed(changed)
    np.testing.assert_array_equal(again.classes_, model.classes_)
    np.testing.assert_array_equal(
        again.predict_proba(query), model.predict_proba(query)
    )


# ----- change calibration --------------------------------------------------------


def test_change_calibration_reads_released_forecasts_only() -> None:
    x = np.arange(120.0)
    rows = pl.DataFrame({"level": 40 + x, "wave": np.sin(x)})
    model = PyraBoost(iterations=3).fit(rows, 2.3 * x + 2)
    log = pl.DataFrame(
        {
            "entity": ["A", "A", "B", "A", "A", "A"],
            "time": [1, 2, 2, 3, 4, 5],
            "known_at": [3, 4, 4, 5, 6, 7],
            "level": [30.0, 2, 7, 5, 7, 3],
            "forecast": [32.0, 6, 13, 7, 5, 11],
            "target": [30.0, 4, 9, 3, 20, 1e8],
        }
    )
    # Released by step 4: forecast changes 2, 4, 6 and outcomes 0, 2, 2.
    share = (4 * 2 + 6 * 2) / (2**2 + 4**2 + 6**2)
    scaled = model.with_change_calibration(log, reference="level", as_of=4)
    assert scaled.info_["change_weight"] == pytest.approx(share)
    assert scaled.info_["change_rows"] == 3
    level = rows["level"].to_numpy()
    expected = level + share * (model.predict(rows) - level)
    np.testing.assert_allclose(scaled.predict(rows), expected)
    assert "change_weight" not in model.info_
    panel = pn.as_panel(log, entity="entity", time="time")
    same = model.with_change_calibration(panel, reference="level", as_of=4)
    np.testing.assert_array_equal(same.predict(rows), scaled.predict(rows))
    with pytest.raises(ValueError, match="as_of"):
        model.with_change_calibration(log, reference="level")
    with pytest.raises(ValueError, match="input feature"):
        model.with_change_calibration(log, reference="price", as_of=4)


# ----- inputs --------------------------------------------------------------------


@pytest.mark.parametrize("calendar", [False, True])
def test_every_kind_of_panel_gives_the_same_answer(calendar: bool) -> None:
    frame: pl.DataFrame = delayed()
    cutoff: Any = 40
    if calendar:
        start = dt.date(2024, 1, 1)
        cutoff = start + dt.timedelta(days=40)
        day = {
            c: pl.lit(start) + pl.duration(days=c) for c in ("day", "known", "ready")
        }
        frame = frame.with_columns(**day)
        frame = frame.with_columns(pl.col("known").cast(pl.Datetime("us")))
    own = {"entity": None, "time": None}
    panel = pn.as_panel(frame, entity="shop", time="day")
    model = fit_delayed(panel, as_of=cutoff, **own)
    query = at(frame, cutoff).drop("later", "known")
    expected = model.predict(query)
    for other in (frame, frame.lazy(), to_pandas(frame)):
        again = fit_delayed(other, as_of=cutoff)
        assert again.info_ == model.info_
        np.testing.assert_array_equal(again.predict(query), expected)
    for q in (
        query.lazy(),
        to_pandas(query),
        pn.as_panel(query, entity="shop", time="day"),
    ):
        np.testing.assert_array_equal(model.predict(q), expected)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(model)).predict(query), expected
    )
    with pytest.raises(ValueError, match="Conflicting panel axes"):
        fit_delayed(panel, as_of=cutoff, entity="x")


def test_every_kind_of_table_gives_the_same_answer() -> None:
    x, y, query = table()
    frame = pl.DataFrame(x, schema=["a", "b", "c"])
    before = x.copy()
    expected = PyraBoost(iterations=10).fit(x, y).predict(query)
    np.testing.assert_array_equal(x, before)
    for data in (frame, frame.lazy(), to_pandas(frame)):
        model = PyraBoost(iterations=10).fit(data, pl.Series(y))
        q = pl.DataFrame(query, schema=["a", "b", "c"])
        np.testing.assert_array_equal(model.predict(q), expected)
        np.testing.assert_array_equal(model.predict(q.select("c", "a", "b")), expected)
    with pytest.raises(ValueError, match="Missing: \\['c'\\]"):
        model.predict(q.drop("c"))


def test_categories_missing_values_and_new_levels() -> None:
    x, y, _ = table()
    city = np.array(["oslo", "bern", None], dtype=object)[np.arange(len(x)) % 3]
    values = np.where(np.arange(len(x)) % 11 == 0, np.nan, x[:, 0])
    frame = pl.DataFrame({"a": values, "city": city, "empty": np.nan, "same": 1.0})
    y = y + 3 * (city == "oslo")
    model = PyraBoost(iterations=10).fit(frame, y)
    assert model.info_["categorical"] == 1
    query = frame.head(6).with_columns(
        city=pl.Series(["oslo", "bern", None, "rome", "oslo", "bern"])
    )
    out = model.predict(query)
    assert np.isfinite(out).all()
    as_category = frame.with_columns(pl.col("city").cast(pl.Categorical))
    same = PyraBoost(iterations=10).fit(as_category, y).predict(query)
    np.testing.assert_array_equal(same, out)


def test_an_anchor_learns_the_change_from_a_column() -> None:
    x, y, query = table()
    model = PyraBoost(iterations=10).fit(x, y + x[:, 2], anchor=2)
    change = PyraBoost(iterations=10).fit(x, y + x[:, 2] - x[:, 2])
    np.testing.assert_allclose(
        model.predict(query), change.predict(query) + query[:, 2], atol=1e-9
    )


def test_adaptive_smoothing_returns_its_parts() -> None:
    x, y, query = table()
    parts = PyraBoost(smoothing="adaptive").fit(x, y).predict_components(query)
    for name, options in (("smoothed", {}), ("trees", {"smoothing": "none"})):
        same = PyraBoost(**options).fit(x, y).predict(query)
        np.testing.assert_array_equal(parts[name], same)


@pytest.mark.parametrize(
    "values",
    [
        pl.Series([1, None, 3], dtype=pl.Int16),
        pl.Series([1.5, None, float("inf")]),
        pl.Series([True, None, False]),
        pl.Series(["a", None, "b"]),
        pl.Series([dt.date(2024, 1, 1), None, dt.date(2024, 7, 1)]),
        pl.Series([dt.datetime(2024, 7, 1, 3), None]).dt.replace_time_zone(
            "Europe/London"
        ),
        pl.Series([dt.timedelta(hours=3), None]),
        pl.Series(["a", None, "b"], dtype=pl.Categorical),
        pl.Series(["b", None, "a"], dtype=pl.Enum(["b", "a"])),
        pl.Series([decimal.Decimal("1.25"), None]),
    ],
    ids=lambda s: str(s.dtype).split("(")[0],
)
def test_polars_columns_become_the_same_pandas_values(values: pl.Series) -> None:
    out = series(values)
    for got, want in zip(out, values.to_list(), strict=True):
        if want is None:
            assert pd.isna(got)
        else:
            assert got == (pd.Timestamp(want) if isinstance(want, dt.date) else want)


# ----- clear errors --------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"engine": "rotating"}, "Unknown engine 'rotating'. Available: 'auto', 'catb"),
        ({"task": "ranking"}, "Unknown task"),
        ({"stabilize": "later"}, "Unknown stabilize"),
        ({"iterations": 0}, "iterations must be a whole number of at least 1"),
        ({"iterations": 2.5}, "iterations must be a whole number"),
        ({"depth": 17}, "at most 16"),
        ({"learning_rate": -0.1}, "learning_rate must be positive"),
        ({"threads": 0}, "threads must be"),
        ({"stabilize": "paired"}, "dated regression"),
    ],
)
def test_options_are_checked(options: dict[str, Any], message: str) -> None:
    x, y, _ = table()
    with pytest.raises(ValueError, match=message):
        PyraBoost(**options).fit(x, y)


def test_tables_are_checked() -> None:
    x, y, query = table()
    bad: list[tuple[Any, Any, str]] = [
        (x[:0], y[:0], "no rows"),
        (x[:, :0], y, "no columns"),
        (x[:1], y[:1], "at least two rows"),
        (x[:, 0], y, "two-dimensional"),
        (x, y[1:], "one target per row"),
        (x, None, "Pass a target"),
        (x, np.where(y > 2, np.nan, y), "missing values"),
        (x, np.where(y > 2, np.inf, y), "Nonfinite"),
        (pl.DataFrame({"a": [[1], [2]]}), [1.5, 2.0], "'a' holds List"),
    ]
    for data, target, message in bad:
        with pytest.raises(ValueError, match=message):
            PyraBoost(iterations=3).fit(data, target)
    with pytest.raises(ValueError, match="two or more classes"):
        PyraBoost("classification").fit(x, np.ones(len(x)))
    with pytest.raises(ValueError, match="Fit PyraBoost"):
        PyraBoost().predict(x)
    model = PyraBoost(iterations=3).fit(x, y)
    with pytest.raises(ValueError, match="Features differ"):
        model.predict(query[:, :2])
    with pytest.raises(ValueError, match="classifier"):
        model.predict_proba(query)


def test_constant_inputs_give_a_constant() -> None:
    x, y, query = table()
    np.testing.assert_allclose(
        PyraBoost().fit(x, np.full(len(x), 4.25)).predict(query), 4.25
    )
    flat = PyraBoost(iterations=3).fit(np.ones_like(x), y)
    np.testing.assert_allclose(flat.predict(np.ones_like(query)), y.mean())


def test_panels_are_checked() -> None:
    frame = delayed()
    no_shop = pl.when(pl.col("day") == 4).then(None).otherwise("shop")
    bad: list[tuple[Any, dict[str, Any], str]] = [
        (pl.concat([frame, frame.head(1)]), {}, "one row per time"),
        (frame.with_columns(shop=no_shop), {}, "must not be missing"),
        (frame.drop("known"), {}, "Columns not in the table"),
        (frame, {"as_of": None}, "also needs as_of"),
        (frame, {"as_of": 0}, "at least two"),
        (frame, {"as_of": dt.date(2024, 1, 1)}, "one clock"),
        (frame, {"features": "x"}, "list of column names"),
        (frame, {"features": ["x", "later"]}, "column of its own"),
        (frame.with_columns(known=pl.lit(99)), {}, "at least two"),
    ]
    for data, changes, message in bad:
        with pytest.raises(ValueError, match=message):
            fit_delayed(data, **changes)
    with pytest.raises(ValueError, match="never as a second array"):
        PyraBoost().fit(frame, frame["later"], features=["x"], as_of=40, **KEYS)


# ----- the equations, against a slower direct solution ---------------------------


@pytest.mark.parametrize(("n", "d"), [(11, 5), (9, 25)])
def test_leave_one_out_equals_refitting(n: int, d: int) -> None:
    rng = np.random.default_rng(41)
    z = rng.normal(size=(n, d))
    z -= z.mean(axis=0)
    y = np.eye(3)[np.arange(n) % 3]
    _, penalty, _, loo = leave_one_out(z, y)
    design = np.column_stack((np.ones(n), z))
    ridge = np.diag([0.0] + [penalty] * d)
    for i in range(n):
        a, b = np.delete(design, i, axis=0), np.delete(y, i, axis=0)
        expected = design[i] @ np.linalg.solve(a.T @ a + ridge, a.T @ b)
        np.testing.assert_allclose(loo[i], expected, atol=1e-9)


@pytest.mark.parametrize("steps", [10, 86])
def test_pooled_change_equals_a_direct_regression(steps: int) -> None:
    z = np.random.default_rng(413).normal(size=(5, steps)).cumsum(axis=1)
    z[-1] = 17.0
    change = np.diff(z, axis=1)
    size = np.sqrt((change**2).mean(axis=1))
    lag = min(change.shape[1] // 3, 28)
    rows, labels, last = [], [], []
    for row, scale in zip(change, size, strict=True):
        u = row / scale if scale else row
        for t in range(lag, len(u) + 1):
            past = [*u[t - lag : t][::-1], 0.4]
            if t == len(u):
                last.append(past)
            else:
                rows.append(past)
                labels.append(u[t])
    beta = np.linalg.lstsq(
        np.vstack([rows, np.sqrt(10) * np.eye(lag + 1)]),
        np.r_[labels, np.zeros(lag + 1)],
        rcond=None,
    )[0]
    out, used = pooled_change(z)
    assert used == lag
    np.testing.assert_allclose(out, z[:, -1] + np.array(last) @ beta * size, atol=1e-9)
    assert out[-1] == 17.0


def test_the_paired_check_never_sees_the_step_it_forecasts() -> None:
    z = np.random.default_rng(12).normal(size=(11, 90))
    before = level_and_change(z, 60, 28, 30)
    for step in (0, 13, 29):
        altered = z.copy()
        altered[:, 60 + step :] *= -1e6
        after = level_and_change(altered, 60, 28, 30)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a[:, : step + 1], b[:, : step + 1])
    flat = np.ones((10, 25)) * np.arange(10)[:, None]
    np.testing.assert_array_equal(paired(flat)[0], flat[:, -1])


def test_pooled_weights_shrink_and_ignore_units() -> None:
    day, shop = np.tile(np.arange(32), 3), np.repeat(["a", "b", "c"], 32)
    change = np.repeat([1.0, 30.0, 0.0], 32)
    truth = np.repeat([1.0, -20.0, 0.0], 32)
    base, dates, own = pooled_weights(change, truth, day, shop)
    assert dates == 32 and 0 <= own["b"] < base < own["a"] <= 1
    assert own["c"] == pytest.approx(base)
    size = np.where(shop == "b", 1e5, 0.003)
    assert pooled_weights(change * size, truth * size, day, shop)[2] == pytest.approx(
        own
    )


def test_three_weights_minimize_the_penalized_error() -> None:
    rng = np.random.default_rng(40)
    prior = np.array([0.0, 0.5, 0.5])
    step = np.linspace(0, 1, 41)
    grid = np.array([(a, b, 1 - a - b) for a in step for b in step if a + b <= 1])
    for i in range(12):
        x = rng.normal(size=(5, 3)) + np.array([0, i * 0.1, 0.5])
        gram, strength = x.T @ x / 5, 0.03 if i % 2 else 0.9

        def cost(w: np.ndarray, g: Any = gram, s: float = strength) -> Any:
            return np.sum(w @ g * w, axis=-1) + s * np.sum((w - prior) ** 2, axis=-1)

        w = simplex_three(gram, prior, strength)
        assert w.min() >= 0 and w.sum() == pytest.approx(1)
        assert cost(w) <= cost(grid).min() + 1e-9


def test_folds_cover_every_row_once_and_the_scale_moves_the_right_way() -> None:
    y = np.arange(203) % 5
    seen: list[int] = []
    for train, test in partitions(y, 11):
        assert not np.intersect1d(train, test).size
        assert np.ptp(np.bincount(y[test])) <= 1
        seen.extend(test)
    np.testing.assert_array_equal(np.sort(seen), np.arange(len(y)))
    right = 2 * np.eye(5)[y]
    assert inverse_temperature(right, y, 0) > 1 > inverse_temperature(-right, y, 0)


def test_a_history_that_overflows_is_an_error_and_a_false_alarm_is_not() -> None:
    from panelary.pyra._boost import _onestep

    z = np.random.default_rng(0).normal(size=(6, 60)).cumsum(axis=1)
    want = _onestep.paired(z)
    with np.errstate(all="raise", under="ignore"):
        got = _onestep.paired(z)
    np.testing.assert_array_equal(got[0], want[0])
    with pytest.raises(FloatingPointError, match="Divide the target"):
        _onestep.paired(z * 1e308)
