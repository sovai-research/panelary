"""PyraChange: the prototype's numbers, what it sees, and what it refuses."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from panelary import PanelFrame
from panelary.pyra import PyraChange
from panelary.pyra import change as pyra_change


def recording(name: str) -> np.ndarray:
    """1,200 rows that change at 400 and go back at 700, in several guises."""
    noise = np.random.default_rng(5).normal(size=(1200, 3))
    seg = np.searchsorted([400, 700], np.arange(1200), side="right")
    level = np.array([[0, 0, 5], [2, -1, 5], [0, 0, 5]])[seg]
    if name == "moving":
        return noise + level - [0, 0, 5]
    if name == "still":
        return 0.01 * noise * [1, 1, 0] + level
    if name == "rhythm":
        return np.sin(np.cumsum(np.array([0.2, 0.9, 0.2])[seg])) + 0.1 * noise[:, 0]
    if name == "one still":
        return np.array([1.0, 3.0, 1.0])[seg] + 0.001 * noise[:, 0]
    if name == "one short":
        return (noise[:, 0] * np.array([1, 6, 1])[seg])[300:760]
    if name == "few rows":
        return noise[:32] + 9 * (np.arange(32) >= 16)[:, None]
    sign = np.array([1, -1, 1])[seg]
    return np.column_stack((noise[:, 0], noise[:, 0] * sign + 0.1 * noise[:, 1]))


# Computed once with the NumPy version of the research prototype (not with this
# package), under the settings measured at nogpu.ai, on `recording(name)`.
GOLDEN = {
    "moving": ("moments", [400, 696], [3.742272, 4.0683662]),
    "still": ("steps", [400, 700], [46.3406079, 45.9998155]),
    "rhythm": ("spectral", [384, 768], [1.8129472, 1.8309085]),
    "one still": ("contrast", [400, 700], [46.2067908, 46.1799838]),
    "one short": ("contrast", [94, 396], [2.7902203, 1.9395003]),
    "few rows": ("contrast", [], []),
    "link": ("contrast", [400, 700], [3.2165823, 3.5680764]),
}


@pytest.mark.parametrize("name", GOLDEN)
def test_matches_the_prototype(name: str) -> None:
    mode, changes, strength = GOLDEN[name]
    x = recording(name)
    model = PyraChange(dependence=name == "link").fit(x)
    assert model.params_["mode"] == mode
    assert model.changes_.tolist() == changes
    np.testing.assert_allclose(model.strength_, strength, rtol=1e-5)
    # The state in the middle is new, and the last one is the first one again.
    expected = np.repeat([0, 1, 0][: len(changes) + 1], np.diff([0, *changes, len(x)]))
    np.testing.assert_array_equal(model.states_, expected)


def test_explains_every_change() -> None:
    model = PyraChange().fit(recording("moving"))
    records = model.explain()
    assert [r["index"] for r in records] == model.changes_.tolist()
    assert [(r["before"], r["after"]) for r in records] == [(0, 1), (1, 0)]
    assert all(r["strength"] > 0 and r["width"] > 0 for r in records)
    records.clear()
    assert len(model.explain()) == 2


def test_is_not_point_in_time() -> None:
    """The docs say that later rows move earlier changes. They do."""
    x = recording("moving")[:900]
    then = PyraChange().fit(x).changes_
    later = PyraChange().fit(np.r_[x, x + 60]).changes_
    assert then.tolist() == [402, 696]
    assert later[later < 900].tolist() == [400]


def test_flips_in_dependence_need_the_option() -> None:
    x = recording("link")
    assert not len(PyraChange().fit(x).changes_)
    assert PyraChange(dependence=True).fit(x).changes_.tolist() == [400, 700]
    # With more than a few channels, random mixes stand in for the pairs.
    wide = np.column_stack([x + 0.1 * recording("moving")[:, :1] for _ in range(4)])
    assert PyraChange(dependence=True).fit(wide).changes_.tolist() == [400, 700]


def test_one_noisy_channel_needs_a_second_column_for_level() -> None:
    """A limit that the docs state, and the way around it."""
    x = np.random.default_rng(3).normal(size=2000)
    x[1000:] += 5
    assert not len(PyraChange().fit(x).changes_)
    both = np.column_stack((x, np.abs(x)))
    assert PyraChange().fit(both).changes_.tolist() == [1000]


@pytest.mark.parametrize("name", ["moving", "still", "rhythm", "one still"])
@pytest.mark.parametrize("factor", [2.0**-70, 2.0**400])
def test_units_do_not_matter(name: str, factor: float) -> None:
    x = recording(name)
    a, b = PyraChange().fit(x), PyraChange().fit(x * factor)
    np.testing.assert_array_equal(a.changes_, b.changes_)
    np.testing.assert_allclose(a.strength_, b.strength_, rtol=1e-9)


@pytest.mark.parametrize("shape", [(16,), (600,), (600, 4), (40000,)])
@pytest.mark.parametrize("value", [0.0, 0.1, -1e9])
def test_nothing_changes_in_a_constant(shape: tuple[int, ...], value: float) -> None:
    model = PyraChange().fit(np.full(shape, value))
    assert not len(model.changes_) and not len(model.strength_)
    assert model.explain() == [] and not model.states_.any()


def test_input_is_left_alone_and_may_be_a_list() -> None:
    x = recording("still")
    before = x.copy()
    a = PyraChange().fit(x)
    np.testing.assert_array_equal(x, before)
    b = PyraChange().fit(x.tolist())
    np.testing.assert_array_equal(a.changes_, b.changes_)


def test_refuses_what_it_cannot_split() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        PyraChange().fit(np.empty((0, 2)))
    with pytest.raises(ValueError, match="nonempty"):
        PyraChange().fit(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="at least 16 rows, got 15"):
        PyraChange().fit(np.arange(15))
    for bad in (np.nan, np.inf):
        x = recording("moving")
        x[3, 1] = bad
        with pytest.raises(ValueError, match="finite"):
            PyraChange().fit(x)


# --------------------------------------------------------------------------- #
# On a panel
# --------------------------------------------------------------------------- #
def panel() -> pl.DataFrame:
    """Three machines: one changes twice, one never, one once."""
    x = recording("moving")
    quiet = np.random.default_rng(8).normal(size=(500, 3))
    once = np.random.default_rng(9).normal(size=(800, 3))
    once[300:] += 3
    day = date(2020, 1, 1)
    parts = [("b", x), ("a", quiet), ("c", once)]
    return pl.concat(
        pl.DataFrame(v, schema=["heat", "load", "sound"]).with_columns(
            pl.lit(name).alias("machine"),
            pl.Series("day", [day + timedelta(days=i) for i in range(len(v))]),
        )
        for name, v in parts
    )


def test_panel_lists_changes_by_entity() -> None:
    df = panel()
    out = pyra_change(df, entity="machine", time="day")
    assert out.schema == {
        "machine": pl.String,
        "day": pl.Date,
        "strength": pl.Float64,
    }
    assert out["machine"].to_list() == ["b", "b", "c"]  # "a" never changes
    start = date(2020, 1, 1)
    assert [(d - start).days for d in out["day"]] == [400, 696, 300]
    alone = PyraChange().fit(recording("moving"))
    np.testing.assert_array_equal(out["strength"][:2], alone.strength_)


def test_panel_takes_any_container_and_any_row_order() -> None:
    df = panel()
    out = pyra_change(df, entity="machine", time="day")
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=1)
    for data in (shuffled, shuffled.lazy()):
        assert pyra_change(data, entity="machine", time="day").equals(out)
    assert pyra_change(PanelFrame(df, entity="machine", time="day")).equals(out)


def test_entities_do_not_see_each_other() -> None:
    df = panel()
    out = pyra_change(df, entity="machine", time="day")
    other = df.with_columns(
        pl.when(pl.col("machine") == "c").then(1e6).otherwise("heat").alias("heat")
    )
    other = pyra_change(other, entity="machine", time="day")
    keep = pl.col("machine") != "c"
    assert out.filter(keep).equals(other.filter(keep))


def test_panel_columns_and_empty_answer() -> None:
    df = panel().filter(pl.col("machine") == "a")
    out = pyra_change(df, columns=["heat", "load"], entity="machine", time="day")
    assert out.shape == (0, 3) and out.schema["day"] == pl.Date
    linked = pl.DataFrame(recording("link"), schema=["x", "y"]).with_columns(
        pl.lit(1).alias("e"), pl.int_range(pl.len()).alias("t")
    )
    assert pyra_change(linked, entity="e", time="t").is_empty()
    out = pyra_change(linked, dependence=True, entity="e", time="t")
    assert out["t"].to_list() == [400, 700]


def test_panel_errors_name_the_problem() -> None:
    df = panel()
    keys = {"entity": "machine", "time": "day"}
    first = pl.int_range(pl.len()).over("machine") == 5
    hole = df.with_columns(pl.when(~first).then("heat").alias("heat"))
    with pytest.raises(ValueError, match="'a' has missing.*pyra.impute"):
        pyra_change(hole, **keys)
    short = df.filter((pl.col("machine") != "c") | (pl.col("heat") > 5))
    with pytest.raises(ValueError, match="1 of 3 entities have fewer than 16.*'c'"):
        pyra_change(short, **keys)
    with pytest.raises(ValueError, match="at most one row per time"):
        pyra_change(pl.concat([df, df.head(1)]), **keys)
    with pytest.raises(ValueError, match="no rows"):
        pyra_change(df.clear(), **keys)
    with pytest.raises(ValueError, match="not in the panel"):
        pyra_change(df, columns="pressure", **keys)
    with pytest.raises(ValueError, match="not numeric: \\['note'\\]"):
        pyra_change(df.with_columns(note=pl.lit("1")), columns="note", **keys)
    with pytest.raises(ValueError, match="rename"):
        pyra_change(df.rename({"day": "strength"}), entity="machine", time="strength")
