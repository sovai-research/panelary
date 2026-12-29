"""PyraCluster: the published numbers, the promises about time, and the errors.

The expected values under "golden" come from the reference implementation that was
measured at https://nogpu.ai/d/clu, run once on the inputs built here (NumPy 2.6,
SciPy 1.18, one thread) and copied by hand. They are not output of this package.
The inputs are rounded and were chosen so that noise a thousand times larger than
the rounding of another BLAS leaves the groups as they are.
"""

from __future__ import annotations

import datetime as dt
import math
import pickle

import numpy as np
import polars as pl
import pytest

pytest.importorskip("scipy")

from panelary import PanelFrame
from panelary.pyra import PyraCluster
from panelary.pyra import cluster as pyra_cluster
from panelary.pyra._cluster import _count, _graph, _history, _partition, _pyramid


def same_groups(a, b) -> float:
    """The share of rows on which two groupings agree, whatever the numbers."""
    a, b = np.asarray(a), np.asarray(b)
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    assert a.max() == b.max()
    assert len(set(table.argmax(1))) == a.max() + 1
    return table.max(1).sum() / len(a)


def digits(text: str) -> np.ndarray:
    return np.array([int(c) for c in text])


def rings() -> np.ndarray:
    """A ring in a ring, and a blob beside them: 60 rows each."""
    r = np.random.default_rng(0)
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    c = np.c_[np.cos(a), np.sin(a)]
    x = np.r_[c, 3 * c, [6, 0] + c * 0.3] + r.normal(scale=0.08, size=(180, 2))
    return np.round(x, 3)


def overlapping() -> np.ndarray:
    """1,400 rows in five clouds that overlap, taking turns."""
    r = np.random.default_rng(5)
    c = r.normal(size=(5, 10)) * 1.6
    x = c[np.arange(1400) % 5] + r.normal(scale=1.6, size=(1400, 10))
    return np.round(x, 3)


def series(channels: int) -> np.ndarray:
    """24 series on 40 dates in three groups that take turns, a tenth missing."""
    r = np.random.default_rng(3)
    f = r.normal(size=(channels, 3, 40))
    x = f[:, np.arange(24) % 3] + r.normal(scale=0.8, size=(channels, 24, 40))
    x = np.round(x + r.normal(size=(channels, 1, 40)) * 0.5, 3).transpose(1, 2, 0)
    x[r.random(x.shape) < 0.1] = np.nan
    return x


# --- golden: the reference implementation ------------------------------------


@pytest.mark.parametrize("preset", ["balanced", "fast"])
def test_golden_shapes_that_are_not_round(preset) -> None:
    label = PyraCluster(3, preset=preset).fit_predict(rings())
    assert label.tolist() == [0] * 60 + [1] * 60 + [2] * 60


@pytest.mark.parametrize(
    ("preset", "sizes", "every_21st", "new"),
    [
        (
            "balanced",
            [270, 299, 280, 267, 284],
            "0241302413024130241322413024130241322113024130312101413014130244322",
            "13024132141302413024",
        ),
        (
            "fast",
            [263, 232, 282, 325, 298],
            "0241302413324130243322333024130241322413024330332301413014430244322",
            "13024132341302413024",
        ),
        (
            "broad",
            [271, 275, 290, 290, 274],
            "0241302413024130243302413024130241322113024330332301413014130244322",
            "13024132341302413024",
        ),
    ],
)
def test_golden_groups_and_predictions(preset, sizes, every_21st, new) -> None:
    x = overlapping()
    model = PyraCluster(5, preset=preset).fit(x)
    assert same_groups(model.labels_[::21], digits(every_21st)) >= 0.95
    got = np.sort(np.bincount(model.labels_))
    np.testing.assert_allclose(got, np.sort(sizes), atol=14)
    got = model.predict(np.round(x[3::71] + 0.25, 3))
    assert same_groups(got, digits(new)) >= 0.9


def test_golden_projection() -> None:
    expected = [8.52021, 8.10484, 4.90496, 4.11181, 2.82959]
    z = PyraCluster(5).fit(overlapping())._z
    np.testing.assert_allclose(z.var(0)[:5], expected, rtol=1e-4)
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-5)


def test_golden_group_counts() -> None:
    model = PyraCluster().fit(overlapping())
    assert (model.n_clusters_, model.group_rule_) == (7, "modularity")
    model = PyraCluster().fit(rings())
    assert (model.n_clusters_, model.group_rule_) == (2, "components")


def test_golden_link_weights() -> None:
    x = np.array([[0.0], [1], [3], [7], [12], [14]], np.float32)  # no ties
    idx, dist = _graph.neighbours(x, 3, 0)
    assert idx.tolist() == [
        [1, 2, 3],
        [0, 2, 3],
        [1, 0, 3],
        [2, 4, 1],
        [5, 3, 2],
        [4, 3, 2],
    ]
    expected = [
        [0.0, 1.0, 0.6932, 0.108301, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.20902, 0.0, 0.0],
        [0.6932, 1.0, 0.0, 1.0, 0.146248, 0.18884],
        [0.108301, 0.20902, 1.0, 0.0, 0.670953, 0.396123],
        [0.0, 0.0, 0.146248, 0.670953, 0.0, 1.0],
        [0.0, 0.0, 0.18884, 0.396123, 1.0, 0.0],
    ]
    np.testing.assert_allclose(_graph.links(idx, dist).toarray(), expected, atol=1e-6)


@pytest.mark.parametrize(
    ("k", "modularity", "average", "vote"),
    [
        (2, "010100111101", "000000100000", "000000100000"),
        (3, "010100222102", "000000100002", "000000100002"),
        (4, "010102333123", "000100200003", "000000122003"),
    ],
)
def test_golden_merging(k, modularity, average, vote) -> None:
    w = np.array(
        [
            [2, 0, 3, 0, 3, 0, 0, 0, 1, 0, 1, 1],
            [0, 2, 0, 0, 2, 3, 0, 2, 1, 3, 0, 1],
            [3, 0, 2, 0, 3, 3, 0, 1, 0, 0, 2, 0],
            [0, 0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0],
            [3, 2, 3, 0, 2, 0, 0, 0, 3, 1, 0, 0],
            [0, 3, 3, 0, 0, 2, 2, 0, 0, 0, 3, 0],
            [0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 3],
            [0, 2, 1, 0, 0, 0, 0, 2, 3, 0, 3, 3],
            [1, 1, 0, 0, 3, 0, 0, 3, 2, 0, 0, 2],
            [0, 3, 0, 2, 1, 0, 2, 0, 0, 2, 0, 1],
            [1, 0, 2, 0, 0, 3, 0, 3, 0, 0, 2, 3],
            [1, 1, 0, 0, 0, 0, 3, 3, 2, 1, 3, 2],
        ],
        float,
    )
    mass = np.array([1, 2, 1, 3, 1, 1, 9, 1, 2, 1, 1, 4.0])
    before = w.copy()
    assert _partition.by_modularity(w, mass, k).tolist() == digits(modularity).tolist()
    assert _partition.by_average(w, mass, k).tolist() == digits(average).tolist()
    assert _partition.by_vote(w, mass, k).tolist() == digits(vote).tolist()
    peak = _partition.by_modularity(w, mass, 8, peak=True)
    assert peak.tolist() == digits("010102333123").tolist()
    np.testing.assert_array_equal(w, before)


@pytest.mark.parametrize(
    ("channels", "half_life", "label", "last_date"),
    [
        (1, None, "102" * 8, [-3.26003, -3.73172, -2.56921]),
        (1, 20, "102" * 8, [-2.49256, -2.78899, -1.89189]),
        (2, None, "210" * 8, [0.71953, 0.61907, 0.29998]),
        (2, 20, "210" * 8, [0.58775, 0.50327, 0.20001]),
    ],
)
def test_golden_histories(channels, half_life, label, last_date) -> None:
    x = series(channels)
    model = PyraCluster(3, rows="history", half_life=half_life).fit(x)
    assert model.labels_.tolist() == digits(label).tolist()
    np.testing.assert_allclose(model._rule.weight[-1], last_date, atol=2e-4)
    # Without a count: about sqrt(24 / 2), or the clear jump in the tree.
    model = PyraCluster(rows="history", half_life=half_life).fit(x)
    assert model.n_clusters_ == 3
    assert model.group_rule_ == ("size" if last_date[0] < -3 else "gap")


# --- the parts ---------------------------------------------------------------


@pytest.mark.parametrize("search", [_graph.cells, _graph.small_cells])
def test_the_searches_for_large_tables_find_the_neighbours(search) -> None:
    r = np.random.default_rng(0)
    x = r.normal(size=(6000, 6)).astype(np.float32)
    true, _ = _graph.exact(x, 15)
    idx, dist = search(x, 15, 0)
    found = np.mean([len(set(a) & set(b)) for a, b in zip(idx, true, strict=True)])
    assert found / 15 > 0.95
    assert (np.diff(dist, axis=1) >= 0).all()
    assert not (idx == np.arange(6000)[:, None]).any()


def test_a_search_that_comes_up_short_is_completed(monkeypatch) -> None:
    """Large tables full of repeated rows leave some rows with few candidates."""
    x = np.random.default_rng(3).normal(size=(500, 2)).astype(np.float32)
    true, far = _graph.exact(x, 15)

    def short(z, k, seed):
        idx, dist = true.copy(), far.copy()
        idx[[3, 77], 9:], dist[[3, 77], 9:] = -1, np.inf
        return idx, dist

    monkeypatch.setattr(_graph, "EXACT_UP_TO", 100)
    monkeypatch.setattr(_graph, "cells", short)
    idx, dist = _graph.neighbours(x, 15, 0)
    np.testing.assert_array_equal(idx, true)
    np.testing.assert_allclose(dist, far, rtol=1e-6)


def test_bridges_join_the_pieces_with_weak_links() -> None:
    sp = pytest.importorskip("scipy.sparse")
    w = np.zeros((11, 11))
    w[:5, :5], w[5:, 5:] = 1, 0.5
    w = sp.csr_matrix(w)
    centre = np.r_[np.zeros((5, 2)), np.full((6, 2), 5.0)]
    joined, pieces = _pyramid.connect(w, centre)
    assert pieces == 2
    assert _pyramid.connect(joined, centre)[1] == 1
    assert (joined - w).max() <= 0.5


def test_genie_does_not_spend_a_group_on_an_island() -> None:
    w = np.zeros((42, 42))
    for part in (slice(0, 20), slice(20, 40), slice(40, 42)):
        w[part, part] = 1
    w[0, 20] = w[20, 0] = 0.5
    w[39, 40] = w[40, 39] = 0.01
    label = _partition.by_average(w, np.ones(42), 2)
    assert np.bincount(label).min() == 20


def test_groups_without_any_link_are_folded() -> None:
    label = np.repeat(np.arange(4), 5)
    assert sorted(np.bincount(_partition.fold(label, 2))) == [5, 15]


def test_cut_gives_the_asked_number_when_heights_tie() -> None:
    tree = _count.ward_tree(np.eye(6))
    for k in range(1, 7):
        assert len(np.unique(_count.cut(tree, k))) == k


# --- the estimator -----------------------------------------------------------


@pytest.mark.parametrize("preset", ["balanced", "fast", "broad"])
def test_as_many_groups_as_asked(preset) -> None:
    x = np.random.default_rng(0).normal(size=(1100, 30))
    for k in (1, 2, 7, 200, 270):
        model = PyraCluster(k, preset=preset).fit(x)
        assert model.n_clusters_ == k == len(np.unique(model.labels_))
        assert model.group_rule_ == "given"
    x = x[:20]
    assert sorted(PyraCluster(20, preset=preset).fit_predict(x)) == list(range(20))


def test_units_do_not_matter_when_they_differ() -> None:
    r = np.random.default_rng(1)
    truth = np.arange(200) % 4
    x = np.where(truth[:, None] == np.arange(4), 6.0, 0.0) + r.normal(size=(200, 4))
    label = PyraCluster(4).fit_predict(x * [1, 10, 1e3, 1e5])
    assert same_groups(label, truth) > 0.97


def test_predict_leaves_the_fit_alone_and_rows_apart() -> None:
    x = overlapping()
    model = PyraCluster(5).fit(x[:1000])
    before = pickle.dumps(model)
    label = model.predict(x[1000:])
    assert pickle.dumps(model) == before
    np.testing.assert_array_equal(model.predict(x[1000:]), label)
    for n in (1, 7, 100):
        np.testing.assert_array_equal(model.predict(x[1000 : 1000 + n]), label[:n])
    np.testing.assert_array_equal(pickle.loads(before).predict(x[1000:]), label)
    assert (model.predict(x[:1000]) == model.labels_).mean() > 0.85
    assert model.predict(x[:0]).shape == (0,)


def test_predict_places_new_histories() -> None:
    x = series(2)
    model = PyraCluster(3, rows="history").fit(x[:18])
    before = pickle.dumps(model)
    label = model.predict(x[18:])
    assert pickle.dumps(model) == before
    np.testing.assert_array_equal(label, model.labels_[:6])
    np.testing.assert_array_equal(model.predict(x[20:]), label[2:])
    np.testing.assert_array_equal(model.predict(x[:18]), model.labels_)
    assert model.predict(x[:0]).shape == (0,)


def test_same_input_same_groups_and_the_input_is_untouched() -> None:
    for model, x in (
        (PyraCluster(5, random_state=3), overlapping()),
        (PyraCluster(3, rows="history"), series(1)),
    ):
        before = x.copy()
        first = model.fit(x).labels_.copy()
        np.testing.assert_array_equal(model.fit(x).labels_, first)
        np.testing.assert_array_equal(x, before)
    x = overlapping()
    from_frame = PyraCluster(5).fit(pl.DataFrame(x)).labels_
    np.testing.assert_array_equal(from_frame, PyraCluster(5).fit(x).labels_)


def test_the_estimate_respects_its_cap() -> None:
    x = overlapping()
    for preset in ("balanced", "fast"):
        assert PyraCluster(preset=preset, max_clusters=1).fit(x).n_clusters_ == 1
        assert PyraCluster(preset=preset, max_clusters=3).fit(x).n_clusters_ <= 3
    model = PyraCluster().fit(np.ones((30, 3)))
    assert (model.n_clusters_, model.group_rule_) == (1, "single")
    assert PyraCluster().fit(np.ones((1, 3))).n_clusters_ == 1
    r = np.random.default_rng(0)
    x = np.repeat([[0.0, 0], [9, 0], [0, 9]], 5, axis=0) + r.normal(size=(15, 2)) / 9
    model = PyraCluster().fit(x)
    assert (model.n_clusters_, model.group_rule_) == (3, "gap")
    history = r.normal(size=(400, 30))
    model = PyraCluster(rows="history").fit(history)
    assert (model.n_clusters_, model.group_rule_) == (14, "size")
    assert PyraCluster(rows="history", max_clusters=5).fit(history).n_clusters_ == 5
    assert PyraCluster(rows="history").fit(history[:1]).n_clusters_ == 1


def test_bad_tables_are_refused() -> None:
    x = overlapping()[:50]
    gap = x.copy()
    gap[3, 2] = np.nan
    for bad, message in (
        (gap, "Missing values"),
        (np.where(np.isnan(gap), np.inf, gap), "Infinite"),
        (x * 1e300, "single precision"),
        (x * 1e19, "too large"),
        (x * 1e-30, "too small"),
        (x[0], "rows by columns"),
        (x[:0], "rows by columns"),
        (x[:, :0], "rows by columns"),
        ([["a", "b"]], "numbers"),
        (np.ones((9, 2)), "All rows are the same"),
        (x[:2], "only 2 rows"),
    ):
        with pytest.raises(ValueError, match=message):
            PyraCluster(3).fit(bad)
    model = PyraCluster(3).fit(x)
    with pytest.raises(ValueError, match="shape"):
        model.predict(x[:, :4])
    with pytest.raises(ValueError, match="Missing values"):
        model.predict(gap)
    with pytest.raises(RuntimeError, match="fit before"):
        PyraCluster(3).predict(x)


def test_bad_histories_are_refused() -> None:
    x = series(1)[:, :, 0]
    flat, short, wild = x.copy(), x.copy(), x.copy()
    flat[4] = 1.7
    short[5, 2:] = np.nan
    wild[0, 0] = np.inf
    for bad, message in (
        (flat, r"Rows \[4\]"),
        (short, r"Rows \[5\]"),
        (wild, "Infinite"),
        (x[:, :2], "at least 3 dates"),
        (x[0], "series by date"),
        (x * 1e25, "too large"),
    ):
        with pytest.raises(ValueError, match=message):
            PyraCluster(3, rows="history").fit(bad)
    with pytest.raises(ValueError, match="half_life"):
        PyraCluster(3, rows="history", half_life=0.1).fit(x)
    model = PyraCluster(3, rows="history").fit(x)
    with pytest.raises(ValueError, match="shape"):
        model.predict(x[:, 1:])
    with pytest.raises(ValueError, match=r"Rows \[4\]"):
        model.predict(flat)


@pytest.mark.parametrize(
    "settings",
    [
        {"n_clusters": 0},
        {"n_clusters": 2.5},
        {"n_clusters": "auto"},
        {"max_clusters": 0},
        {"rows": "columns"},
        {"preset": "best"},
        {"half_life": 5},
        {"rows": "history", "half_life": -1},
        {"rows": "history", "half_life": math.nan},
        {"rows": "history", "preset": "fast"},
    ],
)
def test_bad_settings_are_refused(settings) -> None:
    with pytest.raises(ValueError):
        PyraCluster(**settings)


# --- panels ------------------------------------------------------------------

_DAY = dt.date(2024, 1, 1)
_KEYS = {"entity": "ticker", "time": "date"}


def stocks(n: int = 30, dates: int = 60, seed: int = 0) -> pl.DataFrame:
    """Prices of ``n`` stocks that follow three markets in turn."""
    r = np.random.default_rng(seed)
    market = r.normal(size=(3, dates))
    ret = (market[np.arange(n) % 3] + 0.5 * r.normal(size=(n, dates))) / 100
    return pl.DataFrame(
        {
            "ticker": np.repeat([f"s{i:03}" for i in range(n)], dates),
            "date": [_DAY + dt.timedelta(days=i) for i in range(dates)] * n,
            "ret": ret.ravel(),
            "close": 100 * np.cumprod(1 + ret, axis=1).ravel(),
        }
    )


def test_panel_gives_one_group_per_entity() -> None:
    df = stocks()
    out = pyra_cluster(df, n_clusters=3, columns="ret", **_KEYS)
    assert out.schema == {"ticker": pl.String, "cluster": pl.Int32}
    assert out["ticker"].to_list() == [f"s{i:03}" for i in range(30)]
    assert same_groups(out["cluster"], np.arange(30) % 3) == 1
    wide = df.pivot("date", index="ticker", values="ret").drop("ticker").to_numpy()
    label = PyraCluster(3, rows="history").fit_predict(wide)
    assert out["cluster"].to_list() == label.tolist()


def test_panel_containers_and_row_order_do_not_matter() -> None:
    df = stocks()
    want = pyra_cluster(df, columns="ret", **_KEYS)
    mixed = df.sample(fraction=1, shuffle=True, seed=1)
    for data in (mixed, mixed.lazy(), PanelFrame(mixed, entity="ticker", time="date")):
        keys = {} if isinstance(data, PanelFrame) else _KEYS
        assert pyra_cluster(data, columns="ret", **keys).equals(want)
    numbered = df.with_columns(pl.col("date").to_physical())
    assert pyra_cluster(numbered, columns="ret", **_KEYS).equals(want)


@pytest.mark.parametrize("by", ["history", "latest"])
@pytest.mark.parametrize("n_clusters", [3, None])
def test_later_rows_never_change_an_earlier_grouping(by, n_clusters) -> None:
    df = stocks()
    at = _DAY + dt.timedelta(days=39)
    past = df.filter(pl.col("date") <= at)
    future = df.filter(pl.col("date") > at)
    wild = pl.concat(
        [
            past,
            future.with_columns(ret=pl.lit(None, pl.Float64), close=pl.lit(-1e9)),
            future.with_columns(ticker=pl.lit("a new one ") + pl.col("ticker")),
        ]
    )
    options = {"n_clusters": n_clusters, "by": by, "columns": ["ret", "close"]}
    want = pyra_cluster(past, **options, **_KEYS)
    assert want.height == 30
    for data in (df, wild):
        for when in (at, str(at)):
            got = pyra_cluster(data, at=when, **options, **_KEYS)
            assert got.equals(want)
    earlier = pyra_cluster(df, at=at - dt.timedelta(days=20), **options, **_KEYS)
    assert earlier.height == 30


@pytest.mark.parametrize("zone", [None, "UTC"])
def test_the_cutoff_may_be_text_or_a_datetime(zone) -> None:
    df = stocks().with_columns(
        pl.col("date").cast(pl.Datetime("us")).dt.replace_time_zone(zone)
    )
    end = "2024-02-09" + ("T00:00+00:00" if zone else "")
    want = pyra_cluster(
        df.filter(pl.col("date").dt.date() <= dt.date(2024, 2, 9)), **_KEYS
    )
    for at in (end, dt.datetime.fromisoformat(end)):
        assert pyra_cluster(df, at=at, **_KEYS).equals(want)


def test_changes_are_taken_on_the_shared_dates() -> None:
    df = stocks()
    options = {"n_clusters": 3, **_KEYS}
    first = pl.col("date") > _DAY
    from_returns = pyra_cluster(df.filter(first), columns="ret", **options)
    from_prices = pyra_cluster(df, columns="close", changes="returns", **options)
    assert from_prices.equals(from_returns)
    # A hole in one stock costs that stock the two changes around it.
    hole = (pl.col("ticker") == "s001") & (pl.col("date") == _DAY + dt.timedelta(9))
    after = (pl.col("ticker") == "s001") & (pl.col("date") == _DAY + dt.timedelta(10))
    a = pyra_cluster(df.filter(~hole), columns="close", changes="returns", **options)
    b = pyra_cluster(df.filter(first & ~hole & ~after), columns="ret", **options)
    assert a.equals(b)
    flat = df.with_columns(pl.col("close").log())
    c = pyra_cluster(flat, columns="close", changes="difference", **options)
    assert same_groups(c["cluster"], np.arange(30) % 3) == 1


def test_entities_that_cannot_be_compared_get_null() -> None:
    df = stocks()
    odd = pl.concat(
        [
            df,
            df.filter(pl.col("ticker") == "s000").with_columns(
                ticker=pl.lit("flat"), ret=pl.lit(0.0)
            ),
            df.filter(pl.col("ticker") == "s000")
            .tail(2)
            .with_columns(ticker=pl.lit("new")),
        ]
    )
    out = pyra_cluster(odd, n_clusters=3, columns="ret", **_KEYS)
    assert out.filter(pl.col("cluster").is_null())["ticker"].to_list() == [
        "flat",
        "new",
    ]
    want = pyra_cluster(df, n_clusters=3, columns="ret", **_KEYS)
    assert out.drop_nulls().equals(want)
    last = _DAY + dt.timedelta(days=59)
    gap = df.with_columns(
        pl.when((pl.col("ticker") != "s004") | (pl.col("date") != last)).then("ret")
    )
    out = pyra_cluster(gap, n_clusters=2, columns="ret", by="latest", **_KEYS)
    assert out.filter(pl.col("cluster").is_null())["ticker"].to_list() == ["s004"]


def test_latest_is_the_table_model_on_the_last_rows() -> None:
    df = stocks(n=60)
    out = pyra_cluster(df, n_clusters=4, by="latest", **_KEYS)
    last = df.group_by("ticker", maintain_order=True).last()
    label = PyraCluster(4).fit_predict(last.select("ret", "close"))
    assert out["cluster"].to_list() == label.tolist()


def test_bad_panels_are_refused() -> None:
    df = stocks(n=6, dates=10)
    flat = df.with_columns(ret=pl.lit(1.0), close=pl.lit(None, pl.Float64))
    for data, options, message in (
        (df.head(0), {}, "no rows"),
        (pl.concat([df, df.head(1)]), {}, "at most one row"),
        (df, {"columns": "missing"}, "not in the panel"),
        (df, {"at": dt.date(2020, 1, 1)}, "No rows at or before"),
        (df, {"at": _DAY + dt.timedelta(1)}, "at least 3 dates"),
        (df, {"n_clusters": 7}, "only 6 entities"),
        (flat, {}, "No entity can be compared"),
        (flat, {"by": "latest"}, "No entity can be compared"),
        (df, {"by": "mean"}, "by must be"),
        (df, {"changes": "log"}, "changes must be"),
        (df, {"by": "latest", "changes": "returns"}, "apply to by='history'"),
        (df, {"by": "latest", "half_life": 3}, "apply to by='history'"),
    ):
        with pytest.raises(ValueError, match=message):
            pyra_cluster(data, **options, **_KEYS)


def test_half_life_moves_the_groups_to_recent_dates() -> None:
    """Two halves with different partners: a short memory sees only the second."""
    r = np.random.default_rng(7)
    a, b = np.arange(40) % 2, np.arange(40) // 20
    f = r.normal(size=(2, 2, 60))
    x = np.concatenate([f[0][a], f[1][b]], axis=1) + 0.5 * r.normal(size=(40, 120))
    label = PyraCluster(2, rows="history", half_life=10).fit_predict(x)
    assert same_groups(label, b) == 1
    even = _history.recency(120, math.inf)
    assert even is None
    assert PyraCluster(4, rows="history", half_life=math.inf).fit(x).n_clusters_ == 4
