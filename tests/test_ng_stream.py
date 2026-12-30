"""Guard against future readings, backfilled revisions and cross-entity leakage."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu._stream import fill_history, score_trajectory


def test_missing_prefix_and_no_propagation_of_imputations():
    x = [None, None, 2.0, 4.0, None, None, None, 9.0]
    out = fill_history(x, window=2)
    assert out["value"].to_list() == [None, None, 2.0, 4.0, 3.6, 4.0, None, 9.0]
    assert_frame_equal(fill_history(x[:2], window=2), out[:2], check_exact=True)
    assert_frame_equal(fill_history(x, as_of=1, window=2), out[:2], check_exact=True)
    assert x[4] is None


def test_season_blend_and_unselected_columns():
    df = pl.DataFrame(
        {"t": [1, 0, 2], "low": [0.0, 10.0, float("nan")], "other": [1, 2, 3]}
    )
    # Previous observations 0 and 10 give 2 with inverse squared age.
    # A two-step cycle adds half the weight on the last matching phase.
    out = fill_history(df, columns="low", window=2, season=2)
    assert out["low"].to_list() == [10.0, 0.0, 6.0]
    assert out["other"].to_list() == [2, 1, 3]
    assert out["other"].dtype == df["other"].dtype


@pytest.mark.parametrize(
    "op,options",
    [(fill_history, {"window": 8, "season": 4}), (score_trajectory, {"history": 32})],
)
def test_future_cannot_change_past_even_across_batch_boundaries(op, options):
    x = np.random.default_rng(440).normal(size=(1100, 2))
    if op is fill_history:
        x[5::7, :] = np.nan
    whole = op(x, **options)
    for end in (31, 32, 33, 44, 1053, 1057):
        expected = whole.head(end)
        assert_frame_equal(op(x[:end], **options), expected, check_exact=True)
        altered = x.copy()
        altered[end:] = 1e7
        assert_frame_equal(op(altered, **options).head(end), expected, check_exact=True)


@pytest.mark.parametrize(
    "op,options", [(fill_history, {}), (score_trajectory, {"history": 16})]
)
def test_entities_and_revision_availability_are_independent(op, options):
    s = np.random.default_rng(640).normal(size=45)
    if op is fill_history:
        s[14::3] = np.nan
    first = pl.DataFrame(
        {"id": ["a"] * 45, "t": range(45), "posted": range(45), "v": s}
    )
    # The first entity's early reading is revised during training. The revision
    # and a peer's much larger readings must not affect the scores or the fills.
    later = first.head(1).with_columns(posted=pl.lit(12, pl.Int64), v=1.0e10)
    other = first.with_columns(id=pl.lit("b"), v=1.0e8)
    panel = pl.concat([first, later, other]).reverse()
    expected = op(first, available_at="posted", **options)
    got = op(panel.lazy(), available_at="posted", **options)
    assert_frame_equal(got.filter(pl.col("id") == "a"), expected, check_exact=True)
    assert_frame_equal(
        op(panel, available_at="posted", as_of=24, **options),
        got.filter(pl.col("t") <= 24),
        check_exact=True,
    )


@pytest.mark.parametrize(
    "op,options", [(fill_history, {}), (score_trajectory, {"history": 16})]
)
def test_ignore_late_python_records_before_schema_inference(op, options):
    x = [{"time": i, "known_at": i, "v": i * 0.5} for i in range(25)]
    hidden = [
        {"time": 3, "known_at": 18, "v": "late"},
        {"time": 25, "known_at": 26, "v": "unseen"},
    ]
    expected = op(x, **options)
    assert_frame_equal(op(x + hidden, **options), expected, check_exact=True)
    future = [{"time": 25, "known_at": 25, "v": "bad", "id": "future"}]
    assert_frame_equal(
        op(x + hidden + future, as_of=24, **options), expected, check_exact=True
    )


def test_score_matches_regularised_window_geometry():
    x = np.random.default_rng(112).normal(size=55)
    data = score_trajectory(x, history=32, window=6)
    assert data["anomaly_score"].null_count() == 32
    z = (x - x[:32].mean()) / x[:32].std()
    rows = np.lib.stride_tricks.sliding_window_view(z, 6)
    reference = rows[:27]
    covariance = reference.T @ reference / 27
    # Independent direct solve for the right-edge trajectory, including the
    # current observation. The first score must include the training tail.
    rhs = rows[27:]
    solved = np.linalg.solve(covariance + 0.05 * np.eye(6), rhs.T).T
    residual = rhs - solved @ covariance
    np.testing.assert_allclose(
        data["state_score"][32:], (solved * (solved @ covariance)).mean(axis=1)
    )
    np.testing.assert_allclose(
        data["residual_score"][32:], (residual**2).mean(axis=1) / 0.05
    )
    np.testing.assert_allclose(data["anomaly_score"][32:], (rhs * solved).mean(axis=1))


def test_channel_with_largest_cost_supplies_both_components():
    x = np.random.default_rng(112).normal(size=(48, 2))
    x[-1, 0] = 999.0
    result = score_trajectory(x, history=32)
    assert_frame_equal(
        result, score_trajectory(x.T, history=32, time_axis=1), check_exact=True
    )
    channels = [score_trajectory(y, history=32) for y in x.T]
    for i in range(32, len(x)):
        winner = max(channels, key=lambda c: c["anomaly_score"][i])
        for key in ("anomaly_score", "state_score", "residual_score"):
            assert result[key][i] == winner[key][i]


def test_constant_prefix_and_too_short_prefix():
    y = score_trajectory([3.0] * 22 + [9.0], history=16)
    assert y["anomaly_score"].to_list()[:16] == [None] * 16
    assert y["anomaly_score"].to_list()[16:22] == [0.0] * 6
    assert y["state_score"][-1] == 0.0
    assert y["residual_score"][-1] > 0.0
    assert score_trajectory([4.0], history=16)["anomaly_score"].item() is None


@pytest.mark.parametrize(
    "options",
    [{"window": 0}, {"window": True}, {"window": 1, "season": 2}, {"season": -3}],
)
def test_bad_fill_options(options):
    with pytest.raises(ValueError):
        fill_history([1, 2, 3], **options)


@pytest.mark.parametrize(
    "options", [{"window": 1}, {"window": 65}, {"history": 4}, {"history": 3.0}]
)
def test_bad_score_options(options):
    with pytest.raises(ValueError):
        score_trajectory([1, 2, 3], **options)


def test_guard_data_contract():
    with pytest.raises(ValueError, match="Infinite"):
        fill_history([np.inf])
    with pytest.raises(ValueError, match="complete finite"):
        score_trajectory([2.0, None])
    with pytest.raises(ValueError, match="existing"):
        score_trajectory({"x": [1.0], "anomaly_score": [1]})
