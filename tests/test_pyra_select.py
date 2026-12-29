"""PyraSelect: the prototype's numbers, what it may see, and what it refuses."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from panelary import PanelFrame
from panelary.pyra import PyraSelect
from panelary.pyra import select as pyra_select


def table(name: str) -> tuple[np.ndarray, np.ndarray]:
    """2,000 rows and 12 columns, 9 of them close to column 1, and a target."""
    rng = np.random.default_rng(6)
    if name == "wide":
        x = rng.normal(size=(300, 4200))
        return x, x[:, 7] - x[:, 4100] > 0
    x = rng.normal(size=(2000, 12))
    x[:, 9] = x[:, 1] + 0.3 * x[:, 9]
    noise = rng.normal(size=2000)
    if name == "classes":
        return x, np.digitize(x[:, 1] + x[:, 4] ** 2 + 0.5 * noise, [0.0, 2.0])
    if name == "numbers":
        return x, x[:, 1] + x[:, 4] ** 2 + np.sin(3 * x[:, 6]) + 0.5 * noise
    if name == "copies":
        x[:, 3] = 5 * noise + 0.02 * x[:, 3]
        x[:, 8] = x[:, 3]
        return x, noise
    if name == "pair":
        return x, x[:, 2] * x[:, 5] > 0
    return x, (x[:, 2] * x[:, 5] * x[:, 8] > 0) ^ (x[:, 0] > 1.5)


# Computed once with the NumPy version of the research prototype (not with this
# package) on `table(name)`: the settings, the chosen columns and their scores.
# The first case is the configuration measured at nogpu.ai.
GOLDEN = [
    (
        "classes",
        {"k": 5},
        "stepwise",
        [4, 1, 9, 6, 11],
        [0.1545548, 0.1787635, 0.1551228, 0.0035256, 0.0007789],
    ),
    (
        "classes",
        {"k": 5, "class_weight": "balanced"},
        "stepwise",
        [4, 1, 9, 6, 11],
        [0.1579652, 0.1822095, 0.1580739, 0.0035811, 0.000782],
    ),
    (
        "numbers",
        {"k": 5},
        "stepwise",
        [4, 1, 6, 9, 10],
        [0.3482989, 0.2608424, 0.0996834, 0.2422878, 0.0026722],
    ),
    ("copies", {"k": 3}, "copies", [3, 0, 10], [-1.79e-05, -1.9791491, -1.9918383]),
    ("pair", {"k": 2}, "stepwise", [2, 5], [0.9137835, 0.9102112]),
    (
        "triple",
        {"k": 3, "interaction_order": 3},
        "stepwise",
        [2, 5, 8],
        [0.0003094, 9.59e-05, 7.62e-05],
    ),
    ("wide", {"k": 3}, "ridge", [7, 4100, 1155], [0.0385473, 0.0373776, 0.0047627]),
    (
        "wide",
        {"k": 3, "screen_size": 50},
        "stepwise",
        [7, 4100, 3969],
        [0.2518862, 0.214768, 0.0439077],
    ),
]


@pytest.mark.parametrize(
    ("name", "options", "rule", "chosen", "scores"),
    GOLDEN,
    ids=[f"{g[0]}-{'-'.join(g[1])}" for g in GOLDEN],
)
def test_matches_the_prototype(
    name: str, options: dict, rule: str, chosen: list[int], scores: list[float]
) -> None:
    x, y = table(name)
    classes = name not in ("numbers", "copies")
    model = PyraSelect(**options, classification=classes).fit(x, y)
    assert model.params_["rule"] == rule
    assert model.indices_.tolist() == chosen
    np.testing.assert_allclose(model.scores_[chosen], scores, rtol=1e-3, atol=1e-6)
    assert [r["column"] for r in model.explain()] == chosen


def test_reports_the_group_it_found() -> None:
    x, y = table("triple")
    model = PyraSelect(3, interaction_order=3).fit(x, y)
    assert model.params_["interaction"] == (2, 5, 8)
    x, y = table("classes")
    model = PyraSelect(3, classification=True, interaction_order=2).fit(x, y)
    assert model.params_["interaction"] in ((), (1, 4), (4, 9))


def test_a_repeated_column_waits_its_turn() -> None:
    x, y = table("numbers")
    x[:, 0] = x[:, 4]  # an exact copy of the best column
    assert sorted(PyraSelect(3).fit(x, y).indices_.tolist()) == [0, 1, 6]


def test_the_kind_of_target() -> None:
    x, codes = table("classes")
    names = np.array(["low", "mid", "top"])[codes]
    expected = PyraSelect(3, classification=True).fit(x, codes).indices_
    for y in (names, names.astype(object), codes - 1.0):
        model = PyraSelect(3, classification=True if y.dtype == float else None)
        np.testing.assert_array_equal(model.fit(x, y).indices_, expected)
    with pytest.raises(ValueError, match="say whether they are classes"):
        PyraSelect(3).fit(x, codes)
    amounts = PyraSelect(3, classification=False).fit(x, codes)
    decimals = PyraSelect(3).fit(x, codes.astype(float))
    np.testing.assert_array_equal(amounts.indices_, decimals.indices_)


@pytest.mark.parametrize("name", ["classes", "numbers"])
def test_units_do_not_matter(name: str) -> None:
    x, y = table(name)
    model = PyraSelect(5, classification=name == "classes")
    expected = model.fit(x, y).indices_.tolist()
    scale = np.where(np.arange(12) % 2, 2.0**-90, 2.0**600)
    assert model.fit(x * scale, y).indices_.tolist() == expected
    if name == "numbers":
        assert model.fit(x, y * 2.0**600).indices_.tolist() == expected


@pytest.mark.parametrize("name", ["classes", "numbers", "copies", "wide"])
def test_constant_columns_are_never_chosen(name: str) -> None:
    x, y = table(name)
    x = x[:, :4100] if name == "wide" else x
    x[:, 3:] = 0.1
    model = PyraSelect(10, classification=name in ("classes", "wide")).fit(x, y)
    assert sorted(model.indices_.tolist()) == [0, 1, 2]
    with pytest.raises(ValueError, match="Every column is constant"):
        model.fit(np.full_like(x, 0.1), y)


def test_missing_cells() -> None:
    x, y = table("classes")
    x[::7, 4] = np.nan
    x[::9, 1] = np.inf
    x[:, 0] = np.nan
    before = x.copy()
    model = PyraSelect(11, classification=True).fit(x, y)
    assert set(model.indices_[:3].tolist()) == {1, 4, 9}
    assert 0 not in model.indices_
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(model.transform(x), x[:, model.indices_])


def test_a_class_too_rare_for_the_sample() -> None:
    x, _ = table("classes")
    y = np.zeros(2000, bool)
    missed = np.setdiff1d(
        np.arange(2000), np.random.default_rng(27).choice(2000, 1536, replace=False)
    )
    y[missed[:3]] = True
    with pytest.raises(ValueError, match="constant in the 1,536 sampled rows"):
        PyraSelect(2).fit(x, y)
    three = np.where(y, 2, x[:, 5] > 0)  # one of three classes is not in the sample
    model = PyraSelect(1, classification=True).fit(x, three)
    assert model.indices_.tolist() == [5]


def test_refuses_what_it_cannot_rank() -> None:
    x, y = table("numbers")
    for options, message in [
        ({"k": 0}, "whole number from 1"),
        ({"k": 2.5}, "whole number from 1"),
        ({"class_weight": "even"}, "class_weight"),
        ({"interaction_order": 4}, "interaction_order"),
        ({"k": 5, "screen_size": 4}, "at least `k`"),
        ({"k": 2, "screen_size": 4, "interaction_order": 2}, "work together"),
    ]:
        with pytest.raises(ValueError, match=message):
            PyraSelect(**options)
    for options, a, b, message in [
        ({"k": 13}, x, y, "exceeds the number of columns"),
        ({}, x, y[:-1], "one target per row"),
        ({"k": 1}, x[:3], y[:3], "at least 4 rows"),
        ({}, x[:0], y[:0], "nonempty"),
        ({}, x, np.full(2000, 0.1), "target is constant"),
        ({}, x, np.full(2000, "a"), "1 classes"),
        ({"classification": True}, x, y, "2000 classes"),
        ({}, x, np.where(y > 2, np.nan, y), "missing or infinite"),
        ({}, x, np.array(["a", None] * 1000), "missing values"),
        ({"classification": False}, x, np.array(["a", "b"] * 1000), "numeric"),
        ({"class_weight": "balanced"}, x, y, "needs a target with classes"),
        ({"screen_size": 11}, x, y, "needs a target with classes"),
        ({}, x, y.astype("M8[s]"), "Cannot predict"),
    ]:
        with pytest.raises(ValueError, match=message):
            PyraSelect(**options).fit(a, b)
    with pytest.raises(ValueError, match="Call `fit`"):
        PyraSelect(2).transform(x)
    with pytest.raises(ValueError, match="Expected 12 columns"):
        PyraSelect(2).fit(x, y).transform(x[:, :5])


# --------------------------------------------------------------------------- #
# On a panel
# --------------------------------------------------------------------------- #
KEYS = {"entity": "stock", "time": "day"}


def panel() -> pl.DataFrame:
    x, y = table("numbers")
    return pl.DataFrame(x, schema=[f"x{i}" for i in range(12)]).with_columns(
        pl.Series("stock", np.repeat(["a", "b"], 1000)),
        pl.Series("day", np.tile(np.arange(1000), 2)),
        pl.Series("ret", y),
        pl.Series("up", y > 1),
    )


def test_panel_names_the_columns() -> None:
    df = panel()
    got = pyra_select(df, target="ret", k=3, **KEYS)
    assert got == ["x4", "x1", "x6"]
    frame = PanelFrame(df, entity="stock", time="day")
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=1)
    for data in (frame, frame.lazy(), shuffled, shuffled.lazy()):
        keys = {} if data is frame else KEYS
        assert pyra_select(data, target="ret", k=3, **keys) == got
    few = ["x0", "x6", "x9"]
    assert pyra_select(df, target="up", k=2, columns=few, **KEYS) == ["x9", "x6"]


def test_rows_left_out_have_no_say() -> None:
    """Fit on the training rows, whatever the others hold."""
    df = panel()
    is_test = pl.col("day") >= 700
    expected = pyra_select(df.filter(~is_test), target="ret", k=3, **KEYS)
    assert expected == ["x4", "x1", "x6"]
    # From day 700 on, the target is another column altogether.
    turned = df.with_columns(
        pl.when(is_test).then(1000 * pl.col("x10")).otherwise("ret").alias("ret")
    )
    train = turned.filter(~is_test)
    assert pyra_select(train, target="ret", k=3, **KEYS) == expected
    # Passed in, those rows do decide. So the call belongs inside the fold.
    assert pyra_select(turned, target="ret", k=3, **KEYS)[0] == "x10"
    # A row without a target has no say either.
    unknown = turned.with_columns(pl.when(~is_test).then("ret").alias("ret"))
    assert pyra_select(unknown, target="ret", k=3, **KEYS) == expected
    nan = unknown.with_columns(pl.col("ret").fill_null(np.nan))
    assert pyra_select(nan, target="ret", k=3, **KEYS) == expected


def test_panel_target_types() -> None:
    df = panel().with_columns(
        pl.when("up").then(pl.lit("rise")).otherwise(pl.lit("fall")).alias("word"),
        pl.col("up").cast(pl.Int8).alias("code"),
    )
    kind = pl.Enum(["rise", "fall"])
    df = df.with_columns(pl.col("word").cast(kind).alias("enum"))
    options = {"k": 3, "columns": [f"x{i}" for i in range(12)], **KEYS}
    expected = pyra_select(df, target="up", **options)
    assert set(expected) == {"x4", "x1", "x6"}
    assert set(pyra_select(df, target="word", **options)) == set(expected)
    assert set(pyra_select(df, target="enum", **options)) == set(expected)
    with pytest.raises(ValueError, match="say whether they are classes"):
        pyra_select(df, target="code", **options)
    got = pyra_select(df, target="code", classification=True, **options)
    assert got == expected


def test_panel_errors_name_the_problem() -> None:
    df = panel()
    for options, message in [
        ({"target": "gain"}, "'gain' is not a column"),
        ({"target": "day"}, "must differ from the entity and time"),
        ({"target": "ret", "columns": ["x1", "ret"]}, "cannot be a candidate"),
        ({"target": "ret", "columns": ["x1", "word"], "k": 1}, r"numeric: \['word'\]"),
        ({"target": "ret", "k": 13}, "exceeds the number of candidates"),
        ({"target": "when", "k": 1}, "Cannot predict a target of type"),
    ]:
        data = df.with_columns(
            word=pl.lit("1"), when=pl.lit(0).cast(pl.Datetime), ret=pl.col("ret")
        )
        with pytest.raises(ValueError, match=message):
            pyra_select(data, **options, **KEYS)
    empty = df.with_columns(ret=pl.lit(None, pl.Float64))
    with pytest.raises(ValueError, match="No row has a value for the target"):
        pyra_select(empty, target="ret", k=1, **KEYS)
    with pytest.raises(ValueError, match="No numeric column is left"):
        pyra_select(df.select("stock", "day", "ret"), target="ret", k=1, **KEYS)
