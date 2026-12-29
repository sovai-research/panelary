"""PyraImpute: the numbers of the measured configuration, and nothing from later."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from panelary import PanelFrame
from panelary.pyra import PyraImpute
from panelary.pyra import impute as pyra_impute
from panelary.testing import assert_no_lookahead, assert_prefix_invariant

PRESETS = ("fast", "balanced")
WARMUP = 300


def series(n: int = 420, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Four related columns with a daily pattern, in different units: gappy, full."""
    rng = np.random.default_rng(seed)
    hour = np.arange(n)[:, None]
    common = np.zeros((n, 1))
    for t in range(1, n):
        common[t] = 0.9 * common[t - 1] + rng.normal()
    x = common * [1.0, -0.5, 2.0, 0.8] + 0.4 * rng.normal(size=(n, 4))
    x += 1.5 * np.sin(2 * np.pi * hour / 24 + np.arange(4))
    x = x * [1.0, 10.0, 0.1, 3.0] + [5.0, 200.0, 0.0, -40.0]
    truth = x.copy()
    for j in range(4):
        for start in range(20 + 11 * j, n, 60):
            x[start : start + 12 + 3 * j, j] = np.nan
    return x, truth


def panel(n: int = 420) -> pl.DataFrame:
    """Two entities; ``note`` is not numeric and must pass through."""
    frames = [
        pl.DataFrame(
            {
                "id": name,
                "hour": np.arange(n),
                **{f"v{j}": x[:, j] for j in range(4)},
                "note": "n",
            }
        )
        for name, x in (("a", series(n, 1)[0]), ("b", series(n, 2)[0]))
    ]
    return pl.concat(frames).with_columns(pl.col("^v.$").fill_nan(None))


# ── the same numbers ─────────────────────────────────────────────────────────

# Made with the research code that nogpu.ai measured, not with this package: the
# columns of `series()` were scaled by the mean and (population) standard
# deviation of their readings in the first 300 rows, filled, and scaled back.
CELLS = [(300, 3), (324, 0), (341, 1), (354, 2), (366, 3), (390, 0), (404, 2), (417, 2)]
GOLDEN = {
    "fast": [
        -36.939244,
        4.6047565,
        207.5094975,
        0.0143783,
        -43.8045968,
        6.4704043,
        0.1431322,
        0.4353588,
    ],
    "balanced": [
        -36.670531,
        4.5192485,
        202.7755187,
        0.1449609,
        -43.3088141,
        5.9468481,
        -0.0230507,
        0.3683723,
    ],
}


@pytest.mark.parametrize("preset", PRESETS)
def test_same_fills_as_the_measured_model(preset: str) -> None:
    x, truth = series()
    filled = PyraImpute(preset).impute(x, warmup=WARMUP)
    got = [filled[cell] for cell in CELLS]
    np.testing.assert_allclose(got, GOLDEN[preset], rtol=0, atol=1e-5)
    gap = np.isnan(x)
    gap[:WARMUP] = False
    error = ((filled - truth) / truth.std(axis=0))[gap]
    assert np.sqrt(np.mean(error**2)) < 0.45


def test_fast_is_the_default() -> None:
    x, _ = series()
    np.testing.assert_array_equal(
        PyraImpute().impute(x), PyraImpute("fast").impute(x, warmup=200)
    )


# ── point in time ────────────────────────────────────────────────────────────


def _hard_case(rng: np.random.Generator, d: int, share: float) -> np.ndarray:
    """Related columns with runs of gaps, single gaps and rows with nothing."""
    n = 520
    x = np.cumsum(rng.normal(size=(n, 2)), axis=0) @ rng.normal(size=(2, d)) * 0.2
    x += np.sin(2 * np.pi * np.arange(n)[:, None] / 24) + rng.normal(size=(n, d))
    x[rng.random((n, d)) < share] = np.nan
    x[rng.random(n) < 0.03] = np.nan
    for j in range(d):
        at = int(rng.integers(WARMUP, n - 40))
        x[at : at + 40, j] = np.nan
    return x


@pytest.mark.parametrize("d, share", [(1, 0.1), (2, 0.4), (5, 0.7), (12, 0.2)])
@pytest.mark.parametrize("preset", PRESETS)
def test_no_later_row_moves_a_fill(preset: str, d: int, share: float) -> None:
    """Cut the series at random places, or replace all that follows: same bits."""
    rng = np.random.default_rng(d)
    x = _hard_case(rng, d, share)
    full = PyraImpute(preset).impute(x, warmup=WARMUP)
    assert np.isfinite(full[WARMUP:]).all()
    # 312 and 336 are ends of the 24-row blocks and of a 168-row season block.
    cuts = [301, 312, 313, 336, 337, *rng.integers(WARMUP + 1, len(x), 12)]
    for cut in cuts:
        shorter = PyraImpute(preset).impute(x[:cut], warmup=WARMUP)
        np.testing.assert_array_equal(shorter, full[:cut])
        other = x.copy()
        size = other[cut:].shape
        other[cut:] = rng.normal(size=size) * 10.0 ** rng.integers(-3, 7)
        other[cut:][rng.random(size) < 0.4] = np.nan
        changed = PyraImpute(preset).impute(other, warmup=WARMUP)
        np.testing.assert_array_equal(changed[:cut], full[:cut])


@pytest.mark.parametrize("preset", PRESETS)
def test_panel_function_is_point_in_time(preset: str) -> None:
    df = panel()

    def op(frame: pl.DataFrame) -> pl.DataFrame:
        return pyra_impute(frame, warmup=WARMUP, preset=preset)

    cuts = [301, 335, 336, 359, 360, 400]
    assert_prefix_invariant(op, df, entity="id", time="hour", tol=0.0, cuts=cuts)
    assert_no_lookahead(op, df, entity="id", time="hour", tol=0.0, cuts=cuts)


def test_later_rows_can_come_in_batches() -> None:
    x, _ = series()
    model = PyraImpute().fit(x[:WARMUP])
    full = model.readout(x[WARMUP:])
    np.testing.assert_array_equal(model.readout(x[WARMUP:350]), full[:50])
    np.testing.assert_array_equal(model.readout(x[WARMUP:]), full)
    np.testing.assert_array_equal(PyraImpute().impute(x, warmup=WARMUP)[WARMUP:], full)


# ── what comes back ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("preset", PRESETS)
def test_only_gaps_after_the_warmup_change(preset: str) -> None:
    df = panel()
    out = pyra_impute(df, warmup=WARMUP, preset=preset)
    assert out.columns == df.columns and out.schema == df.schema
    assert out.select("id", "hour", "note").equals(df.select("id", "hour", "note"))
    warm = pl.col("hour") < WARMUP
    assert out.filter(warm).equals(df.filter(warm))
    assert df.filter(warm)["v0"].null_count() > 0
    assert sum(out.filter(~warm).null_count().row(0)) == 0
    for c in ("v0", "v1", "v2", "v3"):
        seen = df[c].is_not_null()
        assert out[c].filter(seen).equals(df[c].filter(seen))


def test_same_container_back() -> None:
    df = panel()
    want = pyra_impute(df, warmup=WARMUP)
    lazy = pyra_impute(df.lazy(), warmup=WARMUP)
    assert isinstance(lazy, pl.LazyFrame) and lazy.collect().equals(want)
    framed = pyra_impute(PanelFrame(df, entity="id", time="hour"), warmup=WARMUP)
    assert isinstance(framed, PanelFrame)
    assert framed.collect().equals(want)
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=0)
    assert pyra_impute(shuffled, warmup=WARMUP).equals(want)


def test_entities_never_meet() -> None:
    df = panel()
    want = pyra_impute(df, warmup=WARMUP).filter(id="a")
    assert pyra_impute(df.filter(id="a"), warmup=WARMUP).equals(want)
    other = df.with_columns(
        pl.when(id="b").then(pl.col("^v.$") * -1e3).otherwise(pl.col("^v.$"))
    )
    assert pyra_impute(other, warmup=WARMUP).filter(id="a").equals(want)


def test_columns_types_and_nan() -> None:
    df = panel().with_columns(
        pl.col("v0").cast(pl.Float32),
        (pl.col("v1") * 100).round().cast(pl.Int64),
        pl.col("v2").fill_null(float("nan")),
    )
    out = pyra_impute(df, columns=["v0", "v1", "v2"], warmup=WARMUP)
    assert out.schema["v0"] == pl.Float32 and out.schema["v1"] == pl.Float64
    assert out["v3"].equals(df["v3"])
    seen = df["v0"].is_not_null()
    assert out["v0"].filter(seen).equals(df["v0"].filter(seen))
    late = out.filter(pl.col("hour") >= WARMUP)
    assert late["v1"].null_count() == 0 and not late["v2"].is_nan().any()
    # A gap keeps the mark it had: NaN stays NaN in the warm-up, null stays null.
    early = out.filter(pl.col("hour") < WARMUP)
    assert early["v2"].is_nan().any() and early["v2"].null_count() == 0
    assert early["v1"].null_count() > 0


def test_input_is_left_alone() -> None:
    x, _ = series()
    before = x.copy()
    PyraImpute("balanced").impute(x, warmup=WARMUP)
    np.testing.assert_array_equal(x, before)


# ── the model ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("preset", PRESETS)
def test_units_do_not_matter(preset: str) -> None:
    x, _ = series()
    scale, shift = np.array([1e-6, 1e5, 3.0, 0.2]), np.array([0.0, 7.0, -2.0, 1.0])
    plain = PyraImpute(preset).impute(x, warmup=WARMUP)
    scaled = PyraImpute(preset).impute(x * scale + shift, warmup=WARMUP)
    sd = np.nanstd(x, axis=0)
    np.testing.assert_allclose(
        (scaled - shift) / scale / sd, plain / sd, rtol=0, atol=1e-7
    )


@pytest.mark.parametrize("preset", PRESETS)
def test_beats_the_last_reading_on_related_columns(preset: str) -> None:
    x, truth = series(1200, seed=3)
    filled = PyraImpute(preset).impute(x, warmup=500)
    last = pl.DataFrame(x).fill_nan(None).select(pl.all().forward_fill()).to_numpy()
    gap = np.isnan(x)
    gap[:500] = False
    sd = truth.std(axis=0)
    ours, theirs = (
        np.sqrt(np.mean(((guess - truth) / sd)[gap] ** 2)) for guess in (filled, last)
    )
    assert ours < 0.6 * theirs


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cycle_of_another_length(preset: str) -> None:
    """A 7-row pattern is found when it is on the menu, and only then."""
    rng = np.random.default_rng(0)
    truth = np.sin(2 * np.pi * np.arange(700) / 7)[:, None] + rng.normal(
        size=(700, 2), scale=0.1
    )
    x = truth.copy()
    x[600:630] = np.nan  # both columns: only the pattern can help
    error = {
        season: np.abs(
            PyraImpute(preset, season=season).impute(x, warmup=500) - truth
        ).max()
        for season in ((7,), None)
    }
    assert error[(7,)] < 0.5 < error[None]


@pytest.mark.parametrize("preset", PRESETS)
def test_awkward_series_give_finite_fills(preset: str) -> None:
    x, truth = series(700)
    copy = np.column_stack([x, x[:, 0], truth.sum(axis=1)])  # singular covariance
    late = x.copy()
    late[:230] = np.nan  # nothing before the rows the mix is learned on
    odd = x.copy()
    odd[1::2] = np.nan  # no two readings in a row
    outage = x.copy()
    outage[320:600] = np.nan
    for case in (copy, late, odd, outage, x[:, :1]):
        filled = PyraImpute(preset).impute(case, warmup=WARMUP)
        assert np.isfinite(filled[WARMUP:]).all()
        spread = np.nanmax(case, axis=0) - np.nanmin(case, axis=0)
        assert (filled[WARMUP:] < np.nanmax(case, axis=0) + spread).all()
        assert (filled[WARMUP:] > np.nanmin(case, axis=0) - spread).all()


def test_one_column_as_a_vector() -> None:
    x, _ = series()
    assert PyraImpute().impute(x[:, 0]).shape == (len(x), 1)


def test_conditional_mean_matches_the_textbook() -> None:
    from panelary.pyra._impute._gaussian import Gaussian, condition

    rng = np.random.default_rng(1)
    root = rng.normal(size=(7, 7))
    g = Gaussian.of(rng.normal(size=7), root @ root.T + 7 * np.eye(7))
    x = rng.multivariate_normal(g.mean, g.cov, size=60)
    x[rng.random(x.shape) < 0.5] = np.nan
    filled, _ = condition(x, g)
    for row, got in zip(x, filled):
        m = np.isnan(row)
        weight = np.linalg.solve(g.cov[np.ix_(~m, ~m)], g.cov[np.ix_(~m, m)])
        want = g.mean[m] + (row[~m] - g.mean[~m]) @ weight
        np.testing.assert_allclose(got[m], want, atol=1e-10)


# ── columns and entities with too little to learn from ───────────────────────


@pytest.mark.parametrize("preset", PRESETS)
def test_a_column_with_nothing_to_learn_stays_empty(preset: str) -> None:
    x, _ = series()
    rare, constant = np.full(len(x), np.nan), np.full(len(x), 0.1)
    rare[::20] = 1.0 + np.arange(len(x[::20]))  # 15 readings in the warm-up
    constant[310:320] = np.nan
    wide = np.column_stack([rare, x, constant])
    with pytest.warns(UserWarning, match=r"Columns \[0, 5\] have fewer than 20"):
        filled = PyraImpute(preset).impute(wide, warmup=WARMUP)
    np.testing.assert_array_equal(filled[:, [0, 5]], wide[:, [0, 5]])
    alone = PyraImpute(preset).impute(x, warmup=WARMUP)
    np.testing.assert_array_equal(filled[:, 1:5], alone)

    df = panel().with_columns(
        pl.when(id="b").then(None).otherwise(pl.col("v0")).alias("v0")
    )
    with pytest.warns(UserWarning, match="0 entities .* and 1 columns"):
        out = pyra_impute(df, warmup=WARMUP, preset=preset).filter(id="b")
    assert out["v0"].null_count() == out.height
    assert out.filter(pl.col("hour") >= WARMUP)["v1"].null_count() == 0


def test_a_short_entity_is_returned_as_it_is() -> None:
    df = panel()
    short = df.filter((pl.col("id") == "a") | (pl.col("hour") < 100))
    with pytest.warns(UserWarning, match="1 entities with gaps have no more than"):
        out = pyra_impute(short, warmup=WARMUP)
    assert out.filter(id="b").equals(short.filter(id="b"))
    assert out.filter(id="a").equals(pyra_impute(df, warmup=WARMUP).filter(id="a"))
    with pytest.raises(ValueError, match="the longest entity has 100"):
        pyra_impute(df.filter(pl.col("hour") < 100))


def test_nothing_to_fill() -> None:
    df = panel().with_columns(pl.col("^v.$").fill_null(1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pyra_impute(df).equals(df)
        assert pyra_impute(df.head(3)).equals(df.head(3))


# ── errors ───────────────────────────────────────────────────────────────────


def test_model_errors() -> None:
    x, _ = series()
    with pytest.raises(ValueError, match="preset must be one of"):
        PyraImpute("best")
    for season in ((0,), (24, 24), (2.5,)):
        with pytest.raises(ValueError, match="season must hold"):
            PyraImpute(season=season)
    with pytest.raises(TypeError, match="A share of the series would move"):
        PyraImpute().impute(x, warmup=0.5)
    with pytest.raises(ValueError, match="needs warmup >= 300"):
        PyraImpute("balanced").impute(x, warmup=100)
    with pytest.raises(ValueError, match="at least 30 rows, got 10"):
        PyraImpute().fit(x[:10])
    with pytest.raises(ValueError, match="nothing to fill"):
        PyraImpute().impute(x[:200])
    with pytest.raises(ValueError, match="nothing to learn from"):
        PyraImpute().fit(np.full((50, 2), np.nan))
    with pytest.raises(ValueError, match="Infinite"):
        PyraImpute().fit(np.where(np.isnan(x), np.inf, x))
    with pytest.raises(ValueError, match="nonempty"):
        PyraImpute().fit(x[:0])
    with pytest.raises(RuntimeError, match="Call fit"):
        PyraImpute().readout(x)
    with pytest.raises(ValueError, match="Expected 4 columns"):
        PyraImpute().fit(x[:200]).readout(x[200:, :3])


def test_panel_errors() -> None:
    df = panel()
    with pytest.raises(ValueError, match="Columns must be numeric"):
        pyra_impute(df, columns=["v0", "note"])
    with pytest.raises(ValueError, match="not in the panel"):
        pyra_impute(df, columns="v9")
    with pytest.raises(ValueError, match="no rows"):
        pyra_impute(df.head(0))
    with pytest.raises(ValueError, match="at most one row per time"):
        pyra_impute(pl.concat([df, df.head(1)]))
    with pytest.raises(ValueError, match=r"Infinite values in \['v1'\]"):
        pyra_impute(df.with_columns(v1=pl.col("v1").fill_null(float("inf"))))
    with pytest.raises(TypeError, match="whole number of rows"):
        pyra_impute(df, warmup=0.2)
