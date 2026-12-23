"""What the search loop promised in its docstrings and did not do.

One class per defect. Every test here failed before the repair.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import polars as pl
import pytest

evolve = pytest.importorskip("panelary.evolve")

from panelary.evolve import _fitness, _search  # noqa: E402
from panelary.evolve._genome import (  # noqa: E402
    canonical_form,
    structural_key,
    to_infix,
)
from panelary.evolve._honest import TrialLedger  # noqa: E402

KEYS = {"entity": "entity", "time": "time"}


def _panel(
    *, horizon: int = 1, n_entities: int = 25, n_times: int = 90, seed: int = 0
) -> pl.DataFrame:
    """Independent noise columns, and a label that sums the next ``horizon`` returns."""
    rng = np.random.default_rng(seed)
    shape = (n_entities, n_times)
    ret = rng.standard_normal((n_entities, n_times + horizon))
    fwd = np.stack([ret[:, k : k + n_times] for k in range(1, horizon + 1)]).sum(axis=0)
    return pl.DataFrame(
        {
            "entity": np.repeat(np.arange(n_entities), n_times),
            "time": np.tile(np.arange(n_times), n_entities),
            "a": rng.standard_normal(shape).ravel(),
            "b": rng.standard_normal(shape).ravel(),
            "style": rng.standard_normal(shape).ravel(),
            "fwd": fwd.ravel(),
        }
    )


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the PBO, which costs far more than the searches in this file."""
    monkeypatch.setattr(TrialLedger, "pbo", lambda self, **_: float("nan"))


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[Any], np.ndarray]]:
    """Every population the search scores, with its scores, in order."""
    calls: list[tuple[list[Any], np.ndarray]] = []
    original = _fitness.PanelEvaluator.evaluate

    def spy(self: Any, genomes: Any, /) -> Any:
        out = original(self, genomes)
        calls.append((list(genomes), np.array([r.score for r in out])))
        return out

    monkeypatch.setattr(_fitness.PanelEvaluator, "evaluate", spy)
    return calls


def _keys(genomes: list[Any]) -> list[int]:
    return [structural_key(canonical_form(g)) for g in genomes]


def _best(genomes: list[Any], scores: np.ndarray, n: int) -> list[int]:
    """Keys of the ``n`` best distinct formulas."""
    ranked = [_keys(genomes)[i] for i in np.argsort(-scores, kind="stable")]
    return list(dict.fromkeys(ranked))[:n]


@pytest.mark.usefixtures("quick")
class TestSelectionKeepsTheBest:
    """Bug: elites and migrants were the first formulas in the list."""

    def test_the_best_formulas_survive_a_generation(self, seen: list[Any]) -> None:
        cfg = evolve.EvolveConfig(
            population=20, generations=4, n_islands=1, elite_frac=0.15, seed=3
        )
        evolve.evolve_features(_panel(), target="fwd", config=cfg, **KEYS)
        assert len(seen) == 4
        for (parents, scores), (children, _) in zip(seen, seen[1:], strict=False):
            assert set(_best(parents, scores, 3)) <= set(_keys(children))

    def test_migrants_are_the_best_of_the_neighbour(self, seen: list[Any]) -> None:
        cfg = evolve.EvolveConfig(
            population=20,
            generations=2,
            n_islands=3,
            migration_every=1,
            elite_frac=0.1,
            seed=5,
        )
        evolve.evolve_features(_panel(), target="fwd", config=cfg, **KEYS)
        first, second = seen[:3], seen[3:6]
        for i in range(3):
            donor, scores = first[(i - 1) % 3]
            assert set(_best(donor, scores, 2)) <= set(_keys(second[i][0]))


@pytest.mark.usefixtures("quick")
class TestIslandReset:
    """Bug: ``reset_every`` was documented and never read."""

    def test_the_worse_half_restarts_around_a_survivors_best(
        self, seen: list[Any]
    ) -> None:
        def run(reset_every: int | None) -> list[Any]:
            seen.clear()
            cfg = evolve.EvolveConfig(
                population=20,
                generations=2,
                n_islands=2,
                migration_every=0,
                reset_every=reset_every,
                seed=7,
            )
            evolve.evolve_features(_panel(), target="fwd", config=cfg, **KEYS)
            return list(seen)

        plain, reset = run(None), run(1)
        tops = [scores.max() for _, scores in reset[:2]]
        winner, loser = int(np.argmax(tops)), int(np.argmin(tops))
        founder = _best(*reset[winner], 1)[0]
        assert founder in _keys(reset[2 + loser][0])
        # The survivor breeds on as before; the loser does not.
        assert _keys(reset[2 + winner][0]) == _keys(plain[2 + winner][0])
        assert _keys(reset[2 + loser][0]) != _keys(plain[2 + loser][0])


@pytest.mark.usefixtures("quick")
class TestHorizon:
    """Bug: the evaluator always ran with a one-period label."""

    @staticmethod
    def _evaluator(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> Any:
        made: list[Any] = []
        original = _fitness.PanelEvaluator.__init__

        def spy(self: Any, *a: Any, **k: Any) -> None:
            original(self, *a, **k)
            made.append(self)

        monkeypatch.setattr(_fitness.PanelEvaluator, "__init__", spy)
        cfg = evolve.EvolveConfig(population=6, generations=1, n_islands=1, seed=0)
        evolve.evolve_features(
            _panel(horizon=8), target="fwd", config=cfg, **KEYS, **kw
        )
        return made[0]

    def test_no_training_label_overlaps_a_test_label(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        h = 8
        ev = self._evaluator(monkeypatch, horizon=h)
        for fold in ev.folds:
            gap = np.abs(fold.train[:, None] - fold.test[None, :]).min()
            assert gap > h, f"{fold.label}: labels {gap} dates apart share returns"

    def test_no_search_label_reaches_into_the_holdout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        h = 8
        ev = self._evaluator(monkeypatch, horizon=h)
        last_search_date = 71  # 90 dates, the last 20% withheld
        assert int(ev._time_values.max()) + h <= last_search_date


def test_decoys_swing_as_much_as_real_formulas_under_a_long_label() -> None:
    """Fresh noise has no memory, so its average IC barely moves; formulas do."""
    h, n_times, n_entities = 13, 240, 40
    rng = np.random.default_rng(0)
    cols = {}
    for name in "abcdefghijkl":
        x = rng.standard_normal((n_times, n_entities))
        for t in range(1, n_times):
            x[t] = 0.97 * x[t - 1] + np.sqrt(1 - 0.97**2) * x[t]
        cols[name] = x.ravel()
    ret = np.cumsum(rng.standard_normal((n_times + h + 1, n_entities)), axis=0)
    frame = pl.DataFrame(
        {
            "entity": np.tile(np.arange(n_entities), n_times),
            "time": np.repeat(np.arange(n_times), n_entities),
            "fwd": (ret[h + 1 :] - ret[1 : n_times + 1]).ravel(),
            **cols,
        }
    )
    ctx = evolve.EvalContext(base_columns=tuple(cols), base_units=("any",) * 12, **KEYS)
    ev = _fitness.PanelEvaluator(frame, ctx=ctx, target="fwd", horizon=h)
    ranks = [
        evolve.Genome(genes=(evolve.Gene("cs_rank", (i,), 0),), n_base=12, out_slot=-1)
        for i in range(12)
    ]

    def swing(results: list[Any]) -> float:
        return float(np.sqrt(np.mean([r.score**2 for r in results])))

    real = swing(ev.evaluate(ranks))
    decoys = swing(ev._decoys_with_memory(ranks, 40, seed=1))
    fresh = swing(ev._noise_results(n_shuffled=20, n_gaussian=20, seed=1))
    assert 0.6 < decoys / real < 1.7, (real, decoys)
    assert fresh < 0.5 * real, (real, fresh)


@pytest.mark.usefixtures("quick")
class TestResidualMode:
    """Bug: the evaluator could score marginal value, the search could not ask."""

    def test_a_restated_library_column_earns_nothing(self) -> None:
        frame = _panel()
        noise = np.random.default_rng(1).standard_normal(frame.height)
        frame = frame.with_columns(
            fwd=pl.col("style") + 0.5 * noise,
            copy=pl.col("style") * 1.0,
        )
        cfg = evolve.EvolveConfig(population=30, generations=2, n_islands=1, seed=2)

        def best(**kw: Any) -> float:
            res = evolve.evolve_features(
                frame,
                target="fwd",
                base_columns=["a", "b", "copy"],
                config=cfg,
                **KEYS,
                **kw,
            )
            return float(res.ledger["best_score"])

        assert best() > 0.6
        assert best(mode="residual", library=["style"]) < 0.15

    def test_library_columns_are_not_offered_as_terminals(self) -> None:
        cfg = evolve.EvolveConfig(population=6, generations=1, n_islands=1, seed=0)
        res = evolve.evolve_features(
            _panel(),
            target="fwd",
            config=cfg,
            mode="residual",
            library=["style"],
            **KEYS,
        )
        assert res.context.base_columns == ("a", "b")

    def test_the_holdout_does_not_credit_the_known_column(self) -> None:
        """The search scored the residual, the holdout the raw label."""
        frame = _panel(n_times=150)
        noise = np.random.default_rng(1).standard_normal(frame.height)
        frame = frame.with_columns(
            fwd=pl.col("style") + 0.5 * noise,
            copy=pl.col("style") * 1.0,
        )
        # Large enough for the holdout to have its five formulas on any Polars.
        cfg = evolve.EvolveConfig(population=40, generations=3, n_islands=1, seed=2)
        res = evolve.evolve_features(
            frame,
            target="fwd",
            base_columns=["copy"],
            config=cfg,
            mode="residual",
            library=["style"],
            **KEYS,
        )
        assert abs(res.diagnostics["holdout_mean_ic"]) < 0.1

    def test_residual_mode_without_a_library_is_refused(self) -> None:
        with pytest.raises(ValueError, match="library"):
            evolve.evolve_features(_panel(), target="fwd", mode="residual", **KEYS)


@pytest.mark.usefixtures("quick")
class TestLedgerAcrossRuns:
    """Bug: a ledger lived and died with one search, so N was never the total."""

    @staticmethod
    def _filled(n: int, seed: int, *, reservoir_size: int = 64) -> TrialLedger:
        rng = np.random.default_rng(seed)
        ledger = TrialLedger(seed=seed, reservoir_size=reservoir_size)
        for i in range(n):
            s = rng.standard_normal(40)
            ledger.record(
                1000 * seed + i,
                float(s.mean()),
                s,
                held_out=float(i),
                complexity=i % 7,
                generation=i // 10,
            )
        return ledger

    def test_a_saved_ledger_comes_back_the_same(self, tmp_path: Any) -> None:
        a = self._filled(50, 1)
        a.save(tmp_path / "a.npz")
        b = TrialLedger.load(tmp_path / "a.npz")
        assert str(b.summary()) == str(a.summary())
        np.testing.assert_array_equal(b.scores(), a.scores())
        np.testing.assert_array_equal(b.held_out(), a.held_out())
        # ... and goes on from there as if it had never stopped.
        for ledger in (a, b):
            for i in range(100):
                ledger.record(i, i / 1e4, np.full(40, i / 1e4) + np.arange(40))
        assert str(b.summary()) == str(a.summary())

    def test_merging_equals_recording_everything_in_one_ledger(self) -> None:
        a, b = self._filled(30, 1), self._filled(25, 2)
        both = TrialLedger(seed=1, reservoir_size=64)
        for src in (a, b):
            for k, s, x in zip(src._key, src._scores, src._reservoir, strict=False):
                both.record(k, s, x)
        merged = a.merge(b)
        assert merged.n_trials == 55 and a.n_trials == 30 and b.n_trials == 25
        assert merged.score_variance == pytest.approx(both.score_variance)
        assert merged.best_key == both.best_key
        np.testing.assert_array_equal(merged.best_series, both.best_series)
        # The same sampled series, so the same correlation, N and PBO.
        assert merged._reservoir_keys == both._reservoir_keys
        np.testing.assert_array_equal(
            merged._reservoir_matrix(), both._reservoir_matrix()
        )

    def test_a_merged_sample_is_fair_to_both_sides(self) -> None:
        """300 trials against 100: three in four sampled series come from the first."""
        big, small = (self._filled(n, s) for n, s in ((300, 1), (100, 2)))
        merged = big.merge(small)
        share = np.mean([k < 2000 for k in merged._reservoir_keys])
        assert len(merged._reservoir_keys) == 64
        assert share == pytest.approx(0.75, abs=0.15)

    @pytest.mark.usefixtures("quick")
    def test_a_search_hands_its_trials_to_the_next(self, tmp_path: Any) -> None:
        cfg = evolve.EvolveConfig(population=6, generations=2, n_islands=1, seed=0)
        kw = {"target": "fwd", "base_columns": ["a", "b"], "config": cfg, **KEYS}
        first = evolve.evolve_features(_panel(), **kw)
        assert first.trials.n_trials == first.ledger["n_trials"] == 12
        first.trials.save(tmp_path / "first.npz")
        second = evolve.evolve_features(
            _panel(), trials=TrialLedger.load(tmp_path / "first.npz"), **kw
        )
        assert second.trials.n_trials == second.ledger["n_trials"] == 24

        # Series are averages per fold, so they are equally long for any panel:
        # only the scope can tell that these are other searches.
        others = {
            "last": (_panel(n_times=120), {}),
            "horizon": (_panel(), {"horizon": 2}),
            "mode": (_panel(), {"mode": "residual", "library": ["style"]}),
        }
        for name, (frame, more) in others.items():
            with pytest.raises(ValueError, match=name):
                evolve.evolve_features(frame, trials=first.trials, **kw, **more)

    def test_ledgers_over_different_periods_do_not_mix(self) -> None:
        a = self._filled(5, 1)
        b = TrialLedger()
        b.record(1, 0.1, np.arange(12.0))
        with pytest.raises(ValueError, match="length"):
            a.merge(b)


def test_the_documented_example_passes_the_horizon() -> None:
    """The docstring said the embargo comes from the label. It cannot."""
    doc = inspect.getdoc(_search.evolve_features) or ""
    assert "the embargo is derived from it" not in doc
    assert "horizon=5" in doc


def test_every_operator_exists_on_the_polars_that_is_allowed() -> None:
    """``ts_kurt`` needs ``Expr.rolling_kurtosis``; the old floor did not have it."""
    assert hasattr(pl.Expr, "rolling_kurtosis")
    frame = _panel(n_entities=4, n_times=30)
    ctx = evolve.EvalContext(
        base_columns=("a",), base_units=("any",), entity="entity", time="time"
    )
    g = evolve.Genome(genes=(evolve.Gene("ts_kurt", (0,), 0),), n_base=1, out_slot=-1)
    out, names = evolve.compile_population([g], ctx, frame.lazy())
    assert out.collect()[names[0]].is_finite().any(), to_infix(g, ctx)
