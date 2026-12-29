"""PyraMap: the reference numbers, the frozen map, the panel function, bad input."""

from __future__ import annotations

import datetime as dt
import pickle

import numpy as np
import polars as pl
import pytest

pytest.importorskip("scipy")

from panelary.core.panel_frame import PanelFrame
from panelary.pyra import PyraMap
from panelary.pyra import map as pyra_map
from panelary.pyra._map import _forces, _graph, _neighbours
from panelary.pyra._map._place import FrozenMap


def _groups(n: int, d: int, count: int, spread: float, seed: int = 1):
    """``count`` equal round groups of rows, and the group of each row."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=(count, d)) * spread
    group = np.arange(n) % count
    return centre[group] + rng.normal(size=(n, d)), group


def _between(xy: np.ndarray, group: np.ndarray) -> np.ndarray:
    """The distances between the middles of the groups on the map."""
    c = np.array([xy[group == g].mean(0) for g in range(group.max() + 1)])
    i, j = np.triu_indices(len(c), 1)
    return np.hypot(*(c[i] - c[j]).T)


def _nearest(a: np.ndarray, k: int, of: np.ndarray | None = None) -> np.ndarray:
    b = a if of is None else of
    d2 = ((b[:, None].astype(float) - a[None]) ** 2).sum(2)
    if of is None:
        np.fill_diagonal(d2, np.inf)
    return np.argsort(d2, axis=1, kind="stable")[:, :k]


def _shared(a: np.ndarray, b: np.ndarray) -> float:
    pairs = zip(a, b, strict=True)
    return float(np.mean([len(set(i) & set(j)) / len(i) for i, j in pairs]))


# ── reference numbers ──────────────────────────────────────────────────────

# The expected values below were printed by the research prototype that was
# measured at nogpu.ai, run on the inputs built here, and not by this package.
# Another BLAS may mirror the map or shift single points, so whole maps are
# compared by the distances between their groups. With mirrored axes and inputs
# disturbed in the seventh digit these move by about 1%; 5% are allowed.


@pytest.mark.parametrize(
    ("shape", "preset", "expected"),
    [
        ((1300, 8, 3, 8.0), "fast-s", [54.81, 60.76, 49.44]),
        ((1300, 8, 3, 8.0), "balanced", [55.20, 61.31, 50.40]),
        (
            (1600, 12, 4, 8.0),
            "fast-s",
            [36.52, 65.73, 59.99, 67.15, 33.89, 49.34],
        ),
        (
            (1600, 12, 4, 8.0),
            "balanced",
            [37.21, 66.28, 60.91, 68.08, 34.37, 50.23],
        ),
    ],
)
def test_map_matches_the_prototype(shape, preset, expected) -> None:
    x, group = _groups(*shape)
    xy = PyraMap(preset).fit_transform(x)
    np.testing.assert_allclose(_between(xy, group), expected, rtol=0.05)


def test_placing_matches_the_prototype() -> None:
    rng = np.random.default_rng(3)
    z = rng.normal(size=(60, 4)).astype(np.float32)
    new = rng.normal(size=(6, 4)).astype(np.float32)
    gap = np.sqrt(((z[:, None].astype(float) - z[None]) ** 2).sum(2))
    np.fill_diagonal(gap, np.inf)
    radius = np.sort(gap, axis=1)[:, :15].mean(1)
    expected = [
        [1.327, 0.065],
        [-5.010, -1.325],
        [0.950, 0.522],
        [5.349, -1.761],
        [3.153, -3.406],
        [0.702, -3.894],
    ]
    got = FrozenMap(z, 4 * z[:, :2], radius, 15).place(new)
    np.testing.assert_allclose(got, expected, atol=0.01)


# ── the parts ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("width", [3, 15, 16, 40, 200, 3000])
def test_top_k_is_exact(width: int) -> None:
    d = np.random.default_rng(width).random((50, width), dtype=np.float32)
    cols, vals = _neighbours.top_k(d, 15)
    k = min(width, 15)
    np.testing.assert_array_equal(vals[:, :k], np.sort(d, axis=1)[:, :k])
    np.testing.assert_array_equal(np.take_along_axis(d, cols[:, :k], 1), vals[:, :k])
    assert (cols[:, k:] == -1).all()


def test_neighbours_are_nearly_all_found() -> None:
    x = _groups(3000, 8, 5, 3.0)[0].astype(np.float32)
    idx, dist = _neighbours.nearest(x, 10)
    assert _shared(_nearest(x, 10), idx) > 0.9
    assert (idx != np.arange(3000)[:, None]).all()
    gap = np.linalg.norm(x[idx].astype(float) - x[:, None], axis=2)
    np.testing.assert_allclose(dist, gap, rtol=1e-5)
    assert (np.diff(dist, axis=1) >= 0).all()


def test_neighbours_when_most_rows_are_the_same() -> None:
    """The cells searched for a row may hold too few others: it still gets all 15."""
    x = np.random.default_rng(0).normal(size=(1500, 4)).astype(np.float32)
    x[100:] = x[100]
    idx, dist = _neighbours.nearest(x, 15)
    assert idx.min() >= 0
    assert all(len(set(row)) == 15 for row in idx)
    assert (dist[100:] == 0).all()
    gap = np.linalg.norm(x[idx].astype(float) - x[:, None], axis=2)
    np.testing.assert_allclose(dist, gap, rtol=1e-5)


@pytest.mark.parametrize("alpha", [0.75, 1.5])
def test_grid_repulsion_tends_to_the_exact_sum(alpha: float) -> None:
    rng = np.random.default_rng(0)
    y = (rng.normal(size=(1600, 2)) * 15).astype(np.float32)
    mass = rng.integers(1, 9, 1600).astype(np.float32)
    exact, total = _forces.repel_exactly(y, mass, alpha)
    for widest, error in ((0.5, 0.1), (0.125, 0.002)):
        grid, grid_total = _forces.repulsion(mass, alpha=alpha, widest=widest)(y)
        assert np.linalg.norm(grid - exact) < error * np.linalg.norm(exact)
        assert grid_total == pytest.approx(total, rel=error)


def test_far_outliers_do_not_blow_up_the_grid() -> None:
    y = np.random.default_rng(0).normal(size=(2000, 2))
    y[0] = 1e6
    assert max(_forces.cover(y, 0.5).size) < 2500


def test_islands_still_merge_to_a_small_top() -> None:
    """Many tight groups with no links between them, as persistent entities give."""
    rng = np.random.default_rng(0)
    z = (rng.normal(size=(1400, 6)) * 20).repeat(6, axis=0)
    z = (z + rng.normal(size=z.shape) / 50).astype(np.float32)
    levels = _graph.pyramid(_neighbours.nearest(z, 4)[0], z, seed=0)
    assert len(levels.top) <= _graph.MAX_TOP
    assert [m.sum() for m in levels.mass] == [len(z)] * len(levels.mass)


# ── the class ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("preset", ["fast-s", "balanced"])
def test_same_seed_same_map(preset: str) -> None:
    x, group = _groups(1500, 10, 5, 6.0)
    xy = PyraMap(preset).fit_transform(x)
    assert xy.shape == (1500, 2)
    assert xy.dtype == np.float32
    np.testing.assert_array_equal(xy, PyraMap(preset).fit_transform(x))
    assert not np.array_equal(xy, PyraMap(preset, random_state=1).fit_transform(x))
    assert (group[_nearest(xy, 10)] == group[:, None]).mean() > 0.98


@pytest.mark.parametrize("preset", ["fast-s", "balanced"])
@pytest.mark.parametrize("n", [30, 200, 1000, 1200])
def test_keeps_neighbours_better_than_two_principal_components(preset, n) -> None:
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, 3)) @ rng.normal(size=(3, 12)) + rng.normal(size=(n, 12))
    x -= x.mean(0)
    flat = x @ np.linalg.svd(x, full_matrices=False)[2][:2].T
    xy = PyraMap(preset).fit_transform(x)
    truth = _nearest(x, 8)
    assert _shared(truth, _nearest(xy, 8)) > _shared(truth, _nearest(flat, 8))
    assert np.ptp(xy, axis=0).max() < 8 * np.sqrt(n)  # it did not fly apart


@pytest.mark.parametrize("n", [5, 6, 9, 15, 46])
def test_very_small_tables(n: int) -> None:
    x = np.random.default_rng(n).normal(size=(n, 3))
    for preset in ("fast-s", "balanced"):
        xy = PyraMap(preset).fit_transform(x)
        assert np.isfinite(xy).all()
        assert len(np.unique(xy, axis=0)) == n


def test_repeated_rows_and_constant_columns() -> None:
    x = np.random.default_rng(0).integers(0, 3, (1500, 4)).astype(float)
    x[:, 1] = 7.0
    assert np.isfinite(PyraMap().fit_transform(x)).all()


@pytest.mark.parametrize("n", [300, 1300])
def test_new_rows_are_placed_alone_and_move_nothing(n: int) -> None:
    x, group = _groups(n + 80, 10, 4, 6.0)
    model = PyraMap().fit(x[:n])
    before = model.embedding_.copy()
    placed = model.transform(x[n:])
    alone = np.concatenate([model.transform(row[None]) for row in x[n:]])
    order = np.random.default_rng(0).permutation(80)
    np.testing.assert_array_equal(placed, alone)
    np.testing.assert_array_equal(placed[order], model.transform(x[n:][order]))
    np.testing.assert_array_equal(placed[:9], model.transform(x[n : n + 9]))
    np.testing.assert_array_equal(model.embedding_, before)
    near = _nearest(before, 5, of=placed)
    assert (group[:n][near] == group[n:, None]).mean() > 0.98
    assert model.transform(x[:0]).shape == (0, 2)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.transform(x[n:]), placed)


@pytest.mark.parametrize(
    ("x", "message"),
    [
        (np.zeros((0, 3)), "at least 5 rows"),
        (np.eye(4), "at least 5 rows"),
        (np.arange(9.0), "Expected a matrix"),
        (np.arange(9.0)[:, None], "at least 2 columns"),
        (np.ones((9, 3)), "Every row is the same"),
        (np.where(np.eye(9), np.nan, 1.0), "missing values"),
        (np.where(np.eye(9), np.inf, 1.0), "must be finite"),
        (np.where(np.eye(9), 1e30, 1.0), "below 1e18"),
    ],
)
def test_bad_tables(x: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PyraMap().fit(x)


def test_bad_settings_and_bad_order_of_calls() -> None:
    x = np.random.default_rng(0).normal(size=(30, 3))
    with pytest.raises(ValueError, match="preset must be one of"):
        PyraMap("fastest")
    with pytest.raises(ValueError, match="n_neighbors"):
        PyraMap(n_neighbors=1)
    with pytest.raises(ValueError, match="Call fit"):
        PyraMap().transform(x)
    with pytest.raises(ValueError, match="at least 20 rows"):
        PyraMap().fit(x[:19]).transform(x)
    with pytest.raises(ValueError, match="fitted on 3 columns, got 2"):
        PyraMap().fit(x).transform(x[:, :2])


# ── the panel ──────────────────────────────────────────────────────────────

_DAYS = [dt.date(2024, 1, d) for d in range(1, 7)]


def _panel(entities: int = 40) -> tuple[pl.DataFrame, np.ndarray]:
    """Two kinds of entity over six days; the last entity starts on the fifth."""
    rng = np.random.default_rng(0)
    kind = np.arange(entities) % 2
    rows = np.repeat(np.arange(entities), 6)
    noise = rng.normal(size=(len(rows), 3))
    frame = pl.DataFrame(
        {
            "name": [f"e{i:03d}" for i in rows],
            "day": _DAYS * entities,
            "a": kind[rows] * 8 + noise[:, 0],
            "b": (kind[rows] * 8 + noise[:, 1]) * 1000,
            "c": noise[:, 2] / 1000,
            "note": ["x"] * len(rows),
        }
    )
    late = (pl.col("name") == f"e{entities - 1:03d}") & (pl.col("day") < _DAYS[4])
    return frame.filter(~late), kind


def test_panel_gives_one_point_per_entity() -> None:
    frame, kind = _panel()
    out = pyra_map(frame, entity="name", time="day")
    assert out.columns == ["name", "day", "map_0", "map_1"]
    assert out["name"].to_list() == [f"e{i:03d}" for i in range(40)]
    assert out["day"].unique().to_list() == [_DAYS[5]]
    xy = out.select("map_0", "map_1").to_numpy()
    assert (kind[_nearest(xy, 5)] == kind[:, None]).mean() > 0.95


def test_panel_reads_nothing_after_the_date() -> None:
    frame, _ = _panel()
    out = pyra_map(frame, at=_DAYS[2], entity="name", time="day")
    assert out.height == 39  # the entity that starts later is not on this map
    assert out["day"].unique().to_list() == [_DAYS[2]]
    later = pl.col("day") > _DAYS[2]
    changed = frame.with_columns(pl.when(later).then(None).otherwise("a").alias("a"))
    for other in (changed, frame.filter(~later), frame.sample(fraction=1, seed=1)):
        same = pyra_map(other, at=_DAYS[2], entity="name", time="day")
        assert same.equals(out)


def test_panel_uses_the_last_row_an_entity_has() -> None:
    frame, _ = _panel()
    gone = frame.filter((pl.col("name") != "e000") | (pl.col("day") < _DAYS[1]))
    out = pyra_map(gone, entity="name", time="day")
    assert out.filter(pl.col("name") == "e000")["day"].to_list() == [_DAYS[0]]


def test_panel_takes_every_container() -> None:
    frame, _ = _panel()
    out = pyra_map(frame, entity="name", time="day")
    assert pyra_map(frame.lazy(), entity="name", time="day").equals(out)
    assert pyra_map(PanelFrame(frame, entity="name", time="day")).equals(out)


def test_panel_scales_columns_unless_told_not_to() -> None:
    frame, _ = _panel()
    keys = {"entity": "name", "time": "day"}
    out = pyra_map(frame, **keys)
    bigger = frame.with_columns(pl.col("c") * 1024, steady=pl.lit(5.0))
    assert pyra_map(bigger, **keys).equals(out)
    raw = pyra_map(frame, scale=False, columns=["a", "b", "c"], **keys)
    x = frame.group_by("name", maintain_order=True).last().select("a", "b", "c")
    np.testing.assert_array_equal(
        raw.select("map_0", "map_1").to_numpy(), PyraMap().fit_transform(x.to_numpy())
    )


def test_panel_errors() -> None:
    frame, _ = _panel()
    keys = {"entity": "name", "time": "day"}
    with pytest.raises(ValueError, match="at least 5, got 0 with a row at or before"):
        pyra_map(frame, at=dt.date(2020, 1, 1), **keys)
    with pytest.raises(ValueError, match="at least 5, got 4"):
        pyra_map(_panel(4)[0], **keys)
    for few in ("a", ["a", "steady"]):
        with pytest.raises(ValueError, match=r"at least 2 columns.*\['a'\]"):
            pyra_map(frame.with_columns(steady=pl.lit(1)), columns=few, **keys)
    with pytest.raises(ValueError, match="at most one row per time"):
        pyra_map(pl.concat([frame, frame]), **keys)
    hole = frame.with_columns(
        pl.when(pl.col("name") != "e003").then("b").otherwise(None).alias("b")
    )
    with pytest.raises(ValueError, match=r"Missing or infinite.*\{'b': 1\}"):
        pyra_map(hole, **keys)
