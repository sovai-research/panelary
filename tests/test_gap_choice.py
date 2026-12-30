"""Cross-check adaptive fills against explicit past-only replays."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu import ng
from nogpu._gap_choice import choose_gaps
from nogpu.pyra import PyraImpute


def test_replay_each_masked_target_independently():
    """Catch using visible truth, using prior fills, or pooling unrelated ages."""
    x = np.sin(np.arange(510) / 4) + np.random.default_rng(5).normal(size=510)
    x[-7:] = np.nan
    warmup = 30
    rng = np.random.default_rng(0)
    model = PyraImpute().fit(x[:warmup, None])
    hidden = x.copy()
    for block in range(warmup, len(x), 12):
        start = block + rng.integers(1, 8)
        hidden[start : start + 4] = np.nan

    def guess(history, i):
        # Stop exactly at the missing cell, and derive both controls by hand.
        before = np.flatnonzero(np.isfinite(history[:i]))
        before = before[i - before <= 96]
        age = min(4, i - before[-1])
        first = model.readout(history[warmup : i + 1, None])[-1, 0]
        last = history[before[-1]]
        weighted = np.average(history[before], weights=1 / (i - before) ** 2)
        return age, np.array([first, last, weighted])

    errors = {age: [] for age in range(1, 5)}
    names = ("impute_a", "last", "weighted")
    counts = Counter()
    expected = x.copy()
    for i in range(warmup, len(x)):
        if np.isnan(x[i]):
            age, choices = guess(x, i)
            earlier = errors[age][-32:]
            winner = np.argmin(np.mean(earlier, axis=0)) if len(earlier) >= 4 else 0
            counts[names[winner]] += 1
            expected[i] = choices[winner]
        elif np.isnan(hidden[i]):
            age, choices = guess(hidden, i)
            errors[age].append(abs(choices - x[i]))
    evidence = np.concatenate(list(errors.values()))
    report, filled = choose_gaps(x, options={"warmup": warmup}, run=True)
    assert set(counts) == set(names)
    assert report["selected"] == "mixed"
    assert report["counts"] == dict(counts, abstain=0)
    assert report["work"] == {
        "fits": 1,
        "matched": len(evidence),
        "controls": 2 * len(evidence) + counts["last"] + counts["weighted"],
    }
    for name, mae in zip(names, evidence.mean(axis=0), strict=True):
        assert report["scores"][name] == pytest.approx(mae)
    np.testing.assert_allclose(filled["value"].to_numpy(), expected, rtol=1e-13)
    assert choose_gaps(x, options={"warmup": warmup}, run=False) == (report, None)


@pytest.mark.parametrize(("preset", "warmup"), [("fast", 30), ("balanced", 300)])
def test_mutation_and_new_gaps_in_a_neighbour_cannot_rewrite_history(preset, warmup):
    options = {"preset": preset, "warmup": warmup, "season": None}
    rng = np.random.default_rng(21)
    n = warmup + 120
    x = rng.normal(size=(n + 300, 2))
    x[:, 0] += 3 * x[:, 1]
    x[[warmup, warmup + 1, warmup + 93, n - 1], 0] = np.nan
    before, original = choose_gaps(x[:n], options=options, run=True)
    assert before["fallbacks"] >= 2
    assert before["reasons"]["lowest_mae"] >= 1
    for changed in (False, True):
        if changed:
            x[n:] = 1e4 * np.arange(300)[:, None]
            x[n::3, 0] = np.nan
            x[n + 1 :: 5, 1] = np.nan
        _, extended = choose_gaps(x, options=options, run=True)
        assert_frame_equal(extended.head(n), original, check_exact=True)
        cut, prefix = choose_gaps(x, options=dict(options, as_of=n - 1), run=True)
        assert cut == before
        assert_frame_equal(prefix, original, check_exact=True)


def test_late_versions_and_unpublished_rows_are_never_training_or_validation_data():
    n = 155
    x = np.arange(n, dtype=np.float32)
    x[[34, 151, 154]] = np.nan
    panel = pl.DataFrame(
        {
            "entity": "private-device",
            "time": np.arange(n),
            "release": np.arange(n),
            "reading": x,
            "note": "leave unchanged",
        }
    )

    # At t=10 the latest timely value wins. Later corrections of the warm-up,
    # earlier probes and the actual gap have all arrived by the final cutoff.
    def revision(t, published):
        return panel.head(1).with_columns(
            pl.lit(t, dtype=pl.Int64).alias("time"),
            pl.lit(published, dtype=pl.Int64).alias("release"),
            pl.lit(float("inf"), dtype=pl.Float32).alias("reading"),
        )

    revised = pl.concat(
        [
            panel,
            revision(10, 9),
            revision(10, 11),
            revision(55, 59),
            revision(151, 152),
            revision(-1, 1),
            revision(n, n),
        ]
    ).reverse()
    options = {"warmup": 30, "available_at": "release", "columns": "reading"}
    report, expected = choose_gaps(panel, options=options, run=True)
    assert "private-device" not in json.dumps(report, allow_nan=False)
    assert expected.schema == panel.schema
    assert expected["note"].equals(panel["note"])
    for live in (False, True):
        current = dict(options, as_of=n - 1, live=live)
        decision, result = choose_gaps(revised, options=current, run=True)
        assert decision == report
        assert_frame_equal(result, expected, check_exact=True)
        assert choose_gaps(revised, options=current, run=False) == (report, None)


def test_single_fit_per_entity_and_no_borrowing_evidence(monkeypatch):
    x = np.arange(200.0)
    x[-2:] = np.nan
    left = pl.DataFrame({"entity": "B", "time": range(len(x)), "v": x})
    y = np.random.default_rng(10).normal(size=400)
    y[60::4] = np.nan
    right = pl.DataFrame({"entity": "A", "time": range(len(y)), "v": y})
    kwargs = {"warmup": 30}
    first, a = choose_gaps(left, options=kwargs, run=True)
    second, b = choose_gaps(right, options=kwargs, run=True)
    assert first["selected"] == "last"
    assert second["counts"]["impute_a"] > 0
    fits = []
    fit = PyraImpute._fit

    def record(model, train):
        fits.append(len(train))
        return fit(model, train)

    monkeypatch.setattr(PyraImpute, "_fit", record)
    report, both = choose_gaps(
        pl.concat([left, right]).reverse(), options=kwargs, run=True
    )
    assert fits == [30, 30]
    assert report["work"]["fits"] == len(fits)
    assert_frame_equal(both, pl.concat([b, a]), check_exact=True)
    assert report["counts"] == {
        name: count + second["counts"][name] for name, count in first["counts"].items()
    }


def test_sparse_evidence_and_unavailable_controls_use_generation_a():
    x = np.arange(150.0)
    x[31:] = np.nan
    report, result = choose_gaps(x, options={"warmup": 30}, run=True)
    assert_frame_equal(result, ng.impute_a(x, warmup=30), check_exact=True)
    assert report["selected"] == "impute_a"
    assert report["fallbacks"] == len(x) - 31
    assert report["reasons"]["no_recent_reading"] == len(x) - 31 - 96
    assert all(value is None for value in report["scores"].values())


def test_warmup_and_unsupported_channels_preserve_missing_representation():
    data = pl.DataFrame(
        {
            "time": range(70),
            "flat": [3.0] * 69 + [None],
            "rising": [None, np.nan, *np.arange(2.0, 70)],
            "int": range(70),
        }
    )
    with pytest.warns(UserWarning, match="only one value"):
        report, result = choose_gaps(data, options={"warmup": 30}, run=True)
    assert report["selected"] == "abstain"
    assert report["counts"]["abstain"] == 3
    assert report["reasons"]["unlearned"] == 1
    assert report["reasons"]["warmup"] == 2
    assert_frame_equal(result, data.with_columns(pl.col("int").cast(pl.Float64)))
    clean, unchanged = choose_gaps(np.arange(10), options={}, run=True)
    assert clean["work"]["fits"] == 0
    assert unchanged["value"].to_list() == list(range(10))


@pytest.mark.parametrize("run", [False, True])
def test_invalid_inputs_fail_in_plan_and_execution(run):
    with pytest.raises(ValueError, match="warm-up"):
        choose_gaps([1.0, None], options={}, run=run)
    with pytest.raises(ValueError, match="Infinite"):
        choose_gaps([1.0, float("inf")], options={}, run=run)
    with pytest.raises(ValueError, match="preset"):
        choose_gaps([1.0], options={"preset": "invalid"}, run=run)
    with pytest.raises(TypeError, match="whole number"):
        choose_gaps(np.arange(40), options={"warmup": 0.2}, run=run)
