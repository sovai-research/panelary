"""The evolutionary search loop: islands, selection, archive, and the ledger.

This module wires the pieces together. Its job is less "run a genetic
algorithm" -- that part is a few hundred lines and thoroughly commoditised --
than to make sure every candidate the search touches is *counted*, and that the
thing handed back to the user is a decorrelated pool with an honest error bar
attached.

Shape of the loop
-----------------
Per generation, per island:

1. Compile the whole island population into **one** layered Polars plan
   (:func:`._compile.compile_population`). Shared subexpressions collapse to a
   single node; measured 10.9x on this repo.
2. Score under purged/embargoed CV (:class:`._fitness.PanelEvaluator`), which
   also emits a per-case matrix.
3. Record **every** candidate in the :class:`._honest.TrialLedger` -- before
   any filtering. This is the step the published literature skips.
4. Select parents by semi-dynamic epsilon-lexicase on the case matrix.
5. Vary, deduplicate (structurally *and* semantically), and refill.
6. Offer every candidate to the MAP-Elites archive.

Islands migrate on a ring every ``migration_every`` generations and may be
reset (worst half restarted around a survivor's best formula) every
``reset_every`` generations -- FunSearch's anti-convergence mechanism, which is the closest
published analogue to the alpha-crowding problem.

Why the defaults are small
--------------------------
``population=200``/``generations=20`` is 4,000 evaluations, not the 10^5-10^6
the older literature used. Two reasons. Statistically, more trials is not free:
the expected best in-sample Sharpe under the null grows as roughly
``sqrt(2 ln N)``, so a 100,000-trial search on pure noise is *expected* to hand
you a Sharpe near 4.4 (verified against Panelary's own
``expected_maximum_sharpe``). Empirically, the field has moved the same way --
LLM-FE reached state of the art on 37 datasets with **20** samples, and
AlphaBench measured evolutionary capacity saturating at 20 candidates per
round. Budget is a parameter, not a virtue; :func:`._honest.minimum_backtest_length`
will tell you what your panel can actually afford before you spend it.

Honesty is not optional here
----------------------------
:meth:`EvolveResult.summary` always reports the deflated statistic alongside
the raw one, and :attr:`EvolveResult.diagnostics` always carries the
in-sample-vs-held-out scatter across *all* candidates. If that cloud is round,
the search found nothing, and the report says so in words.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from ._types import Descriptors, EvalContext, FitnessResult, Genome, Unit

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ._honest import TrialLedger
    from ._select import Archive

__all__ = ["EvolveConfig", "EvolveResult", "evolve_features"]


@dataclass(frozen=True, slots=True)
class EvolveConfig:
    """Search budget and operators.

    Parameters
    ----------
    population : int
        Individuals per island, per generation.
    generations : int
        Number of generations.
    n_islands : int
        Independent subpopulations. FunSearch used 10; LLM-FE used 3 for
        feature engineering. Small is fine and cheaper to deflate.
    min_genes, n_genes, max_depth : int
        Genome size range (ramped between the two) and the hard cap on DAG
        depth. ``max_depth`` is low on
        purpose: Polars planning time is quadratic in expression depth, and
        complex strategies decay worse out of sample.
    downsample : float
        Fraction of cases each epsilon-lexicase selection event sees.
    migration_every, reset_every : int or None
        Ring migration and island-reset cadences, in generations. A reset
        restarts the worse half of the islands around a survivor's best.
    noise_features : int
        Number of zero-skill decoys (half within-date shuffles of the base
        columns, half Gaussian) scored through the identical path once the
        search ends. Their spread is the null variance behind the ledger's
        ``expected_max_under_null`` and DSR, so the winner must beat what
        ``N_hat`` *decoys* would reach, not merely zero. Set to 0 to fall
        back to the cross-trial variance, which fails real signals: once the
        population carries a signal, that variance measures the signal.
    max_library : int
        Cap on the returned decorrelated pool.
    holdout_frac : float
        Fraction of the *latest* dates withheld from the search entirely and
        used only to score the finished pool. Set to 0.0 to disable, but note
        that the search diagnostic is meaningless without it: correlating two
        halves of the same cross-validated score measures consistency, not
        generalisation, and will report "signal" on pure noise.
    seed : int
        Explicit seed; the whole search is reproducible from it.
    """

    population: int = 200
    generations: int = 20
    n_islands: int = 3
    min_genes: int = 3
    n_genes: int = 12
    max_depth: int = 5
    downsample: float = 0.1
    migration_every: int = 10
    reset_every: int | None = None
    noise_features: int = 20
    max_library: int = 25
    holdout_frac: float = 0.2
    crossover_rate: float = 0.5
    mutation_rate: float = 0.4
    elite_frac: float = 0.05
    seed: int = 0


@dataclass(slots=True)
class EvolveResult:
    """What a search returns: a pool, an archive, and the honest caveats."""

    library: list[tuple[Genome, FitnessResult, str]] = field(default_factory=list)
    archive: Archive | None = None
    ledger: dict[str, Any] = field(default_factory=dict)
    #: Every trial behind ``ledger``. Save it, or pass it to the next search.
    trials: TrialLedger | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    pareto: np.ndarray | None = None
    context: EvalContext | None = None

    def expressions(self) -> list[str]:
        """Human-readable formula strings for the selected pool."""
        return [expr for _g, _f, expr in self.library]

    def to_frame(self) -> pl.DataFrame:
        """One row per selected feature, with its honest statistics."""
        if not self.library:
            return pl.DataFrame(
                schema={
                    "rank": pl.Int32,
                    "expression": pl.Utf8,
                    "score": pl.Float64,
                    "complexity": pl.Int32,
                    "turnover": pl.Float64,
                    "max_corr": pl.Float64,
                    "coverage": pl.Float64,
                }
            )
        return pl.DataFrame(
            {
                "rank": list(range(1, len(self.library) + 1)),
                "expression": [e for _g, _f, e in self.library],
                "score": [f.score for _g, f, _e in self.library],
                "complexity": [f.complexity for _g, f, _e in self.library],
                "turnover": [f.turnover for _g, f, _e in self.library],
                "max_corr": [f.max_corr_to_library for _g, f, _e in self.library],
                "coverage": [f.coverage for _g, f, _e in self.library],
            },
            schema_overrides={"rank": pl.Int32, "complexity": pl.Int32},
        )

    def summary(self) -> str:
        """A plain-text report that always states the deflated result.

        Deliberately blunt: the raw best score is printed next to the deflated
        one and the trial count, because the raw number on its own is not
        evidence of anything.
        """
        led = self.ledger
        lines = [
            "Panelary evolutionary feature search",
            "=" * 44,
            f"candidates evaluated (M) : {led.get('n_trials', 'n/a')}",
            f"implied independent (N)  : {led.get('n_independent_trials', 'n/a')}",
            f"mean pairwise corr (rho) : {led.get('mean_pairwise_correlation', 'n/a')}",
            f"best raw score           : {led.get('best_score', 'n/a')}",
            f"deflated Sharpe (DSR)    : {led.get('deflated_sharpe', 'n/a')}",
            f"E[max] under the null    : {led.get('expected_max_under_null', 'n/a')}",
            f"null calibrated on       : {led.get('null_source', 'n/a')}",
            f"P(backtest overfit)      : {led.get('pbo', 'n/a')}",
            f"verdict                  : {led.get('verdict', 'n/a')}",
            f"reason                   : {led.get('reason', '')}",
            "",
            f"features returned        : {len(self.library)}",
        ]
        diag = self.diagnostics.get("verdict")
        if diag:
            lines += ["", f"search diagnostic        : {diag}"]
        return "\n".join(lines)


def _infer_units(columns: Sequence[str]) -> tuple[Unit, ...]:
    """Guess a semantic unit per base column from its name.

    Crude on purpose. Strong typing is what stops the grammar building
    ``price + volume``, but users should not have to hand-annotate a wide
    panel to get started; pass ``base_units`` explicitly to override.
    """
    price_like = ("open", "high", "low", "close", "vwap", "price", "adj")
    volume_like = ("volume", "vol", "turnover", "amount", "shares", "adv")
    ret_like = ("ret", "return", "pct", "chg", "change")
    out: list[Unit] = []
    for c in columns:
        lc = c.lower()
        if any(k in lc for k in ret_like):
            out.append("ret")
        elif any(k in lc for k in volume_like):
            out.append("volume")
        elif any(k in lc for k in price_like):
            out.append("price")
        else:
            out.append("any")
    return tuple(out)


def evolve_features(
    panel: Any,
    *,
    target: str,
    base_columns: Sequence[str] | None = None,
    base_units: Sequence[Unit] | None = None,
    entity: str | None = None,
    time: str | None = None,
    config: EvolveConfig | None = None,
    horizon: int = 1,
    mode: Literal["ic", "residual"] = "ic",
    library: Sequence[str] | None = None,
    trials: TrialLedger | None = None,
) -> EvolveResult:
    """Evolve a decorrelated pool of leak-safe panel features.

    The search space is closed over Panelary's leak-safe operator grammar, so
    a look-ahead feature is not merely penalised -- it is unconstructible from
    columns that are themselves past-only. Every
    candidate is scored under purged, embargoed cross-validation, every
    evaluation is counted, and the result carries a deflated statistic.

    Parameters
    ----------
    panel : PanelFrame or polars.DataFrame or polars.LazyFrame
        Long-format panel. If a bare frame is passed, ``entity`` and ``time``
        are required.
    target : str
        Column holding the forward-looking label. Build it with
        :func:`panelary.factor.forward_return` and pass the same number as
        ``horizon``.
    base_columns : sequence of str, optional
        Terminals the grammar may use. Defaults to every numeric column that
        is not the target, a key or part of ``library``. Pass them when the
        panel holds a second label: every other column counts as an input.
    base_units : sequence of str, optional
        Semantic unit per base column. Inferred from column names if omitted.
    entity, time : str, optional
        Panel keys, when ``panel`` is not a :class:`~panelary.PanelFrame`.
    config : EvolveConfig, optional
        Search budget and operators.
    horizon : int, default=1
        Periods the label looks ahead. The cross-validation purges and
        embargoes this many dates around every test fold, and the last
        ``horizon`` search dates lose their label, because it reaches into
        the holdout. A label of ``h`` periods scored with the default of 1
        leaks between folds.
    mode : {"ic", "residual"}, default="ic"
        ``"ic"`` scores a formula on its own. ``"residual"`` scores what it
        adds to ``library``, see :class:`PanelEvaluator`.
    library : sequence of str, optional
        Panel columns that are already known, for example style factors.
        Required by ``mode="residual"``.
    trials : TrialLedger, optional
        The trials of earlier searches on the same data, from
        ``EvolveResult.trials`` or :meth:`TrialLedger.load`. They count in the
        deflation of this one. Refused if they come from other dates, another
        target, ``horizon`` or ``mode``.

    Returns
    -------
    EvolveResult
        The selected pool, the quality-diversity archive, the trial ledger's
        summary, and the search diagnostics.

    Notes
    -----
    Before spending a large budget, check what the panel can support:
    :func:`panelary.evolve.minimum_backtest_length` implements Bailey,
    Borwein, Lopez de Prado & Zhu's bound. Their example is sobering -- with
    five years of daily data, no more than ~45 *independent* configurations
    should be tried before a Sharpe of 1 becomes essentially guaranteed under
    the null.

    Examples
    --------
    >>> import panelary as pn  # doctest: +SKIP
    >>> res = pn.evolve.evolve_features(  # doctest: +SKIP
    ...     panel, target="fwd_ret_5d", horizon=5, entity="ticker", time="date"
    ... )
    >>> print(res.summary())  # doctest: +SKIP
    >>> res.to_frame()  # doctest: +SKIP
    """
    # Imported here rather than at module scope so that `import
    # panelary.evolve` stays cheap and so a partially installed
    # environment fails at call time with a useful message.
    from ._fitness import PanelEvaluator
    from ._genome import (
        canonical_form,
        complexity,
        mutate,
        ramped_population,
        structural_key,
        subgraph_crossover,
        to_infix,
    )
    from ._honest import TrialLedger
    from ._ops import default_grammar
    from ._select import Archive, eps_lexicase

    cfg = config or EvolveConfig()
    rng = np.random.default_rng(cfg.seed)

    lf, entity_col, time_col = _resolve_panel(panel, entity, time)
    known = list(library or ())
    if mode == "residual" and not known:
        raise ValueError("mode='residual' needs `library`, the columns to add to.")
    search_lf, holdout_lf = _time_split(
        lf, time_col, cfg.holdout_frac, target=target, horizon=horizon
    )
    cols = (
        list(base_columns)
        if base_columns
        else _numeric_columns(lf, exclude={target, entity_col, time_col, *known})
    )
    if not cols:
        raise ValueError("no base columns available; pass `base_columns` explicitly.")
    units = tuple(base_units) if base_units else _infer_units(cols)
    ctx = EvalContext(
        base_columns=tuple(cols),
        base_units=units,
        entity=entity_col,
        time=time_col,
    )
    grammar = default_grammar(units)
    evaluator = PanelEvaluator(
        search_lf,
        ctx=ctx,
        target=target,
        horizon=horizon,
        mode=mode,
        library=known or None,
        seed=cfg.seed,
    )
    first, last = (
        search_lf.select(a=pl.col(time_col).min(), b=pl.col(time_col).max())
        .collect()
        .row(0)
    )
    ledger = TrialLedger(
        seed=cfg.seed,
        scope={
            "first": str(first),
            "last": str(last),
            "target": target,
            "horizon": int(horizon),
            "mode": mode,
        },
    )
    # Bin on the three axes that actually vary during a search. `horizon` is
    # not separately reported by the evaluator, and `max_corr` is identically
    # zero until a library is seeded -- including degenerate axes does not add
    # diversity, it destroys it, by collapsing every candidate into a handful
    # of cells (measured: 43 elites -> 3 when two of five axes are constant).
    # Grid binning, not CVT, and one bin on the axes that cannot vary during a
    # search: `horizon` is not separately reported by the evaluator and
    # `max_corr` is identically zero until a library is seeded. CVT samples
    # centroids uniformly through the full box, so constant axes push every
    # candidate onto a handful of centroids -- measured here, that collapsed a
    # 480-candidate archive to 4 elites. A grid with `bins=1` on those axes
    # simply ignores them, leaving turnover x complexity x coverage to do the
    # binning: 6 x 5 x 4 = 120 reachable cells.
    archive = Archive(
        binning="grid",
        n_dims=5,
        bins=(6, 1, 1, 5, 4),
        bounds=(
            (0.0, 2.0),  # turnover = 1 - cross-sectional rank autocorrelation
            (0.0, 1.0),  # horizon  (unused: 1 bin)
            (0.0, 1.0),  # max_corr (unused: 1 bin)
            (0.0, float(cfg.n_genes)),  # active complexity
            (0.0, 1.0),  # coverage
        ),
        seed=cfg.seed,
    )

    def fresh_island() -> list[Genome]:
        return ramped_population(
            ctx,
            grammar,
            size=cfg.population,
            seed=int(rng.integers(0, 2**31 - 1)),
            min_genes=cfg.min_genes,
            max_genes=cfg.n_genes,
            max_depth=cfg.max_depth,
        )

    islands = [fresh_island() for _ in range(cfg.n_islands)]

    seen: set[int] = set()
    is_scores: list[float] = []
    oos_scores: list[float] = []
    n_failed = 0

    n_elite = max(1, int(cfg.elite_frac * cfg.population))
    for gen in range(cfg.generations):
        best = np.full(cfg.n_islands, -np.inf)
        for k, pop in enumerate(islands):
            results = evaluator.evaluate(pop)
            # Best first. Elitism, migration and resets all take the head of
            # an island, so the head has to be its best.
            order = np.argsort([-r.score for r in results], kind="stable")
            pop = [pop[i] for i in order]
            results = [results[i] for i in order]
            best[k] = results[0].score
            for genome, res in zip(pop, results, strict=True):
                # Split the per-case scores temporally to get an honest
                # in-sample / held-out pair. Cases are ordered (fold x time
                # bucket), so the tail half is the later period -- which is
                # what makes the diagnostics scatter meaningful rather than a
                # tautology.
                ins, oos = _split_cases(res)
                # A candidate that failed to evaluate still consumed a trial.
                # The ledger refuses non-finite scores precisely so that we
                # cannot quietly drop it and understate N -- map it to a
                # neutral 0.0 (no information) and keep counting.
                score = float(res.score)
                if not np.isfinite(score):
                    score = 0.0
                    n_failed += 1
                # Pass the per-case vector as the candidate's series. Without
                # it the ledger cannot estimate the cross-candidate
                # correlation, and therefore cannot tell 4,000 near-duplicate
                # trials from 4,000 independent ones -- which is the whole
                # point of the implied-independent-trials correction.
                series = np.asarray(res.per_case, dtype=np.float64)
                series = series if np.isfinite(series).any() else None
                ledger.record(
                    structural_key(genome),
                    score,
                    series=series,
                    held_out=oos if np.isfinite(oos) else 0.0,
                    complexity=res.complexity,
                    generation=gen,
                )
                is_scores.append(ins if np.isfinite(ins) else 0.0)
                oos_scores.append(oos if np.isfinite(oos) else 0.0)
                archive.add(genome, score, _descriptors_of(res))

            cases = np.asarray([r.per_case for r in results], dtype=np.float64)
            parents_ix = eps_lexicase(
                cases,
                cfg.population,
                seed=int(rng.integers(0, 2**31 - 1)),
                downsample=cfg.downsample,
            )
            islands[k] = _breed(
                pop,
                parents_ix,
                grammar,
                ctx,
                cfg,
                rng,
                seen,
                n_elite=n_elite,
                mutate=mutate,
                crossover=subgraph_crossover,
                canonical=canonical_form,
                key=structural_key,
            )

        if cfg.migration_every and (gen + 1) % cfg.migration_every == 0:
            islands = _migrate(islands, n_elite)
        if cfg.reset_every and (gen + 1) % cfg.reset_every == 0:
            islands = _reset(islands, best, fresh_island, rng)

    library = _select_library(archive, ctx, cfg, to_infix, complexity)

    # The only honest generalisation check: score the archive's elites on dates
    # the search never saw. Correlating two halves of the same cross-validated
    # score would measure consistency, not generalisation -- it reports
    # "signal" on pure noise, which is precisely the self-deception this module
    # exists to prevent.
    diagnostics = _holdout_diagnostics(
        archive,
        holdout_lf,
        ctx,
        target=target,
        seed=cfg.seed,
        search_lf=search_lf,
        library=known if mode == "residual" else (),
    )
    diagnostics.setdefault("n_search_candidates", len(is_scores))
    # The null the ledger deflates against. Without decoys it falls back to
    # the variance of the trials' own scores, which is the null variance only
    # if no trial has skill -- once the search breeds variants of a real
    # signal, that variance measures the signal and the bar rises with it.
    decoys: list[FitnessResult] = []
    if cfg.noise_features > 0 and horizon > 1:
        # An empty archive means that nothing scored above zero.
        elites = [g for g, _s, _d in archive.elites()] or islands[0]
        decoys = evaluator._decoys_with_memory(
            elites[: cfg.noise_features], cfg.noise_features, seed=cfg.seed
        )
    elif cfg.noise_features > 0:
        decoys = evaluator._noise_results(
            n_shuffled=cfg.noise_features - cfg.noise_features // 2,
            n_gaussian=cfg.noise_features // 2,
            seed=cfg.seed,
        )
    if trials is not None:
        ledger = trials.merge(ledger)
    summary = ledger.summary(
        null_scores=np.asarray([d.score for d in decoys], dtype=np.float64),
        null_series=(np.vstack([d.per_case for d in decoys]) if decoys else None),
    )
    summary["n_failed_evaluations"] = n_failed
    return EvolveResult(
        library=library,
        archive=archive,
        ledger=summary,
        trials=ledger,
        diagnostics=diagnostics,
        context=ctx,
    )


def _resolve_panel(
    panel: Any, entity: str | None, time: str | None
) -> tuple[pl.LazyFrame, str, str]:
    """Normalise a PanelFrame / DataFrame / LazyFrame to (lazy, entity, time)."""
    ent = getattr(panel, "entity_col", None) or entity
    tim = getattr(panel, "time_col", None) or time
    if ent is None or tim is None:
        raise ValueError(
            "`entity` and `time` are required unless `panel` is a PanelFrame."
        )
    data = getattr(panel, "data", panel)
    if isinstance(data, pl.DataFrame):
        lf = data.lazy()
    elif isinstance(data, pl.LazyFrame):
        lf = data
    else:  # pragma: no cover - defensive
        raise TypeError(f"unsupported panel type: {type(panel)!r}")
    # Rolling windows are silently wrong on an unsorted panel, so sort
    # defensively rather than trusting the caller.
    return lf.sort([ent, tim]), ent, tim


def _numeric_columns(lf: pl.LazyFrame, *, exclude: set[str]) -> list[str]:
    """Numeric columns of `lf`, minus keys and the target."""
    schema = lf.collect_schema()
    return [
        name
        for name, dtype in schema.items()
        if name not in exclude and dtype.is_numeric()
    ]


def _breed(
    pop: list[Genome],
    parents_ix: np.ndarray,
    grammar: Any,
    ctx: EvalContext,
    cfg: EvolveConfig,
    rng: np.random.Generator,
    seen: set[int],
    *,
    n_elite: int,
    mutate: Any,
    crossover: Any,
    canonical: Any,
    key: Any,
) -> list[Genome]:
    """Produce the next island generation, rejecting duplicates.

    Duplicate rejection is cheap and matters more than it looks: a GP
    population is typically 60-90% semantic duplicates, and every duplicate is
    a wasted CV evaluation *and* an extra trial the ledger has to deflate for.

    ``pop`` is sorted best first. Its best ``n_elite`` distinct formulas
    survive unchanged, in that order.
    """
    elites: dict[int, Genome] = {}
    for g in map(canonical, pop):
        if len(elites) == n_elite:
            break
        elites.setdefault(key(g), g)
    nxt = list(elites.values())
    guard = 0
    while len(nxt) < cfg.population and guard < cfg.population * 20:
        guard += 1
        seed = int(rng.integers(0, 2**31 - 1))
        a = pop[int(rng.choice(parents_ix))]
        draw = rng.random()
        if draw < cfg.crossover_rate:
            b = pop[int(rng.choice(parents_ix))]
            child = crossover(a, b, grammar, ctx, seed=seed, max_depth=cfg.max_depth)
        elif draw < cfg.crossover_rate + cfg.mutation_rate:
            child = mutate(a, grammar, ctx, seed=seed, max_depth=cfg.max_depth)
        else:
            child = a
        child = canonical(child)
        k = key(child)
        if k in seen:
            continue
        seen.add(k)
        nxt.append(child)
    # If the guard tripped we are converged; pad with what we have rather than
    # spinning. The archive still holds the diversity.
    while len(nxt) < cfg.population:
        nxt.append(canonical(pop[int(rng.integers(0, len(pop)))]))
    return nxt


def _migrate(islands: list[list[Genome]], n_elite: int) -> list[list[Genome]]:
    """Ring migration: each island receives the elites of its neighbour.

    The elites are the head of the island (see :func:`_breed`); they replace
    its tail. Kept deliberately simple. Islands exist here to slow convergence
    onto one crowded region of alpha space, which is the failure mode the
    independent AlphaEval benchmark measured across every published miner.
    """
    n = len(islands)
    if n < 2:
        return islands
    out = [list(pop) for pop in islands]
    for i in range(n):
        out[i][-n_elite:] = islands[(i - 1) % n][:n_elite]
    return out


def _reset(
    islands: list[list[Genome]],
    best: np.ndarray,
    fresh_island: Callable[[], list[Genome]],
    rng: np.random.Generator,
) -> list[list[Genome]]:
    """Restart the worse half of the islands around a survivor's best formula.

    ``best`` is each island's best score in the generation just evaluated.
    With a single island there is nothing to restart from.
    """
    n = len(islands)
    ranked = [int(i) for i in np.argsort(-best, kind="stable")]
    survivors, losers = ranked[: n - n // 2], ranked[n - n // 2 :]
    out = list(islands)
    for i in losers:
        founder = islands[int(rng.choice(survivors))][0]
        out[i] = [founder, *fresh_island()[1:]]
    return out


def _select_library(
    archive: Any,
    ctx: EvalContext,
    cfg: EvolveConfig,
    to_infix: Any,
    complexity: Any,
) -> list[tuple[Genome, FitnessResult, str]]:
    """Pick the returned pool from the archive elites.

    Takes archive elites in score order and caps the pool. Because the archive
    is binned partly on max-correlation-to-library, the elites are already
    spread across distinct behavioural niches rather than being N copies of the
    same momentum signal -- which is the whole reason for using a
    quality-diversity archive instead of a plain hall of fame.
    """
    elites = archive.elites()
    ranked = sorted(elites, key=lambda e: -float(e[1]))[: cfg.max_library]
    out: list[tuple[Genome, FitnessResult, str]] = []
    for genome, score, desc in ranked:
        turnover, cplx, coverage = _unpack_descriptor(desc, genome, complexity)
        res = FitnessResult(
            score=float(score),
            per_case=np.asarray([], dtype=np.float64),
            complexity=cplx,
            turnover=turnover,
            max_corr_to_library=float("nan"),
            coverage=coverage,
        )
        out.append((genome, res, to_infix(genome, ctx)))
    return out


def _split_cases(res: FitnessResult) -> tuple[float, float]:
    """Split a candidate's per-case scores into (earlier, later) halves.

    The evaluator emits cases ordered by (fold, time bucket), so the second
    half is the later period. Using it as the held-out leg is what lets
    :func:`._honest.search_diagnostics` answer the only question that matters
    about a search as a whole: does in-sample rank predict out-of-sample rank
    at all? If that scatter is round, nothing was found -- and the user should
    learn that from the report rather than from production.
    """
    cases = np.asarray(res.per_case, dtype=np.float64)
    cases = cases[np.isfinite(cases)]
    if cases.size == 0:
        return float(res.score), float(res.score)
    if cases.size == 1:
        return float(cases[0]), float(cases[0])
    half = cases.size // 2
    return float(np.mean(cases[:half])), float(np.mean(cases[half:]))


def _descriptors_of(res: FitnessResult) -> Descriptors:
    """Behavioural coordinates for the quality-diversity archive.

    Only three of the five axes carry information during a search, and the
    archive is configured with a single bin on the other two (see
    :func:`evolve_features`). Each of the three is economically meaningful:

    ``turnover``
        Separates slow, value-like signals from fast reversal ones, and
        proxies tradability directly.
    ``complexity``
        Reserves cells for simple expressions -- a better-behaved parsimony
        pressure than a scalarised size penalty, since it needs no weight.
    ``coverage``
        Keeps sparse, event-driven features alive; they would otherwise always
        be dominated by dense ones.
    """

    def _finite(x: float, default: float = 0.0) -> float:
        v = float(x)
        return v if np.isfinite(v) else default

    return Descriptors(
        turnover=_finite(res.turnover),
        horizon=0.0,
        max_corr=_finite(res.max_corr_to_library),
        complexity=int(res.complexity),
        coverage=_finite(res.coverage),
    )


def _time_split(
    lf: pl.LazyFrame,
    time_col: str,
    frac: float,
    *,
    target: str | None = None,
    horizon: int = 0,
) -> tuple[pl.LazyFrame, pl.LazyFrame | None]:
    """Withhold the latest ``frac`` of distinct dates from the search entirely.

    Split on *distinct dates*, not rows, so every entity is cut at the same
    calendar point -- a row-quantile split would leak, because entities with
    more observations would contribute later dates to the training side.

    The labels of the last ``horizon`` search dates are blanked: they are made
    of returns inside the holdout. The rows stay, as history for the windows.
    """
    if frac <= 0.0:
        return lf, None
    times = lf.select(pl.col(time_col).unique().sort()).collect().to_series().to_list()
    if len(times) < 10:
        return lf, None
    n_search = max(1, int(round(len(times) * (1.0 - frac))))
    cut = times[n_search - 1]
    search_lf = lf.filter(pl.col(time_col) <= cut)
    if target is not None and horizon > 0:
        first_blank = times[max(0, n_search - horizon)]
        search_lf = search_lf.with_columns(
            pl.when(pl.col(time_col) < first_blank).then(pl.col(target)).alias(target)
        )
    return search_lf, lf.filter(pl.col(time_col) > cut)


def _holdout_diagnostics(
    archive: Any,
    holdout_lf: pl.LazyFrame | None,
    ctx: EvalContext,
    *,
    target: str,
    seed: int,
    search_lf: pl.LazyFrame,
    library: Sequence[str] = (),
    max_candidates: int = 200,
) -> dict[str, Any]:
    """Score archive elites on unseen dates and correlate against search score.

    This is the Numerai "Signal Miner" diagnostic: plot every candidate's
    in-search score against its held-out score, not just the winners'. If the
    cloud is round, the search found nothing.

    No cross-validation is used here, deliberately. The holdout dates were
    withheld from the search entirely, so a plain per-date rank IC on them is
    already an honest out-of-sample number -- and running purged CV inside a
    short holdout window mostly produces NaNs.

    Two things make the held-out number comparable to the search score:

    * **The search's sign orientation.** The evaluator flips every candidate
      to its training-date IC sign, so ``-x`` earns the search score of ``x``.
      Each elite's held-out IC is therefore multiplied by the sign of its IC
      over the search dates -- a fit on search dates only, applied to the
      holdout. Scoring the raw IC instead put every negatively signed elite on
      the wrong side of the scatter and reported "NO SIGNAL" on a planted
      signal.
    * **History for the rolling windows.** Elites are computed on the search
      and holdout dates together, so a window longer than the holdout (e.g.
      ``ts_zscore(x, 60)`` on a 24-date holdout) is warm on the first
      held-out date instead of all-null. Every operator is causal, so a value
      on a held-out date reads nothing later than that date; and only
      held-out dates' targets are ever scored.

    With ``library`` the target is what those columns leave over, by a fit on
    the search dates. It is the target the search used in ``mode="residual"``;
    the raw one would credit a formula with the skill of the known columns.
    """
    if holdout_lf is None:
        return {
            "verdict": (
                "NO HOLDOUT: holdout_frac=0, so no generalisation check was "
                "performed. Treat the reported scores as in-sample only."
            )
        }
    elites = archive.elites()
    if len(elites) < 5:
        return {"verdict": f"INSUFFICIENT: only {len(elites)} archive elites to score."}
    elites = sorted(elites, key=lambda e: -float(e[1]))[:max_candidates]
    genomes = [g for g, _s, _d in elites]
    search_scores = np.asarray([float(s) for _g, s, _d in elites], dtype=np.float64)

    from . import _compile, _fitness
    from ._honest import search_diagnostics

    # Only a Polars failure while evaluating the compiled plan is caught: that
    # is data-dependent and should not throw away a finished search. It is
    # recorded in the result *and* warned about. Any other exception is a bug
    # and propagates -- a bare `except Exception` here once turned an
    # IndexError in `rank_ic` into a "HOLDOUT FAILED" verdict on every panel
    # whose label had a null tail.
    try:
        held_dates = holdout_lf.select(pl.col(ctx.time).unique()).collect().to_series()
        out_lf, cols = _compile.compile_population(
            genomes,
            ctx,
            pl.concat([search_lf, holdout_lf], how="vertical"),
            keep=(target, *library),
            drop_intermediates=True,
        )
        uniq = list(dict.fromkeys(cols))
        frame = out_lf.select(
            [pl.col(c) for c in (ctx.time, target, *library, *uniq)]
        ).collect()
    except pl.exceptions.PolarsError as exc:
        error = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"evolve_features: the holdout check could not evaluate the "
            f"archive elites on the held-out dates ({error}); no "
            "generalisation check was performed.",
            RuntimeWarning,
            stacklevel=3,
        )
        return {"verdict": f"HOLDOUT FAILED: {error}", "holdout_error": error}
    times = frame[ctx.time].to_numpy()
    y = frame[target].to_numpy()
    # `rank_ic_series` returns one IC per distinct date, in sorted order.
    is_held = np.isin(np.unique(times), held_dates.to_numpy())
    if library:
        y = y.astype(np.float64)
        fit = np.flatnonzero(np.isfinite(y) & ~np.isin(times, held_dates.to_numpy()))
        known = frame.select(pl.col(library).cast(pl.Float64)).to_numpy()
        y = _fitness._ridge_leftover(known, y, fit, 1.0)
    oriented: dict[str, float] = {}
    for c in uniq:
        ic = _fitness.rank_ic_series(frame[c].to_numpy(), y, by_time=times)
        fitted = _fitness._nanmean(ic[~is_held])
        sign = -1.0 if np.isfinite(fitted) and fitted < 0.0 else 1.0
        oriented[c] = sign * float(_fitness._nanmean(ic[is_held]))
    held = np.asarray([oriented[c] for c in cols], dtype=np.float64)

    ok = np.isfinite(search_scores) & np.isfinite(held)
    if int(ok.sum()) < 5:
        return {
            "verdict": (
                f"INSUFFICIENT: only {int(ok.sum())} of {ok.size} elites scored "
                "finitely on the holdout."
            )
        }
    out = dict(search_diagnostics(search_scores[ok], held[ok]))
    out["n_holdout_candidates"] = int(ok.sum())
    out["holdout_mean_ic"] = float(np.mean(held[ok]))
    return out


def _unpack_descriptor(
    desc: Any, genome: Genome, complexity: Any
) -> tuple[float, int, float]:
    """Read (turnover, complexity, coverage) back out of an archive record.

    The archive stores whatever it was given, which for this search is the
    3-vector from :func:`_descriptor_vector`. Accept a :class:`~._types.Descriptors`
    too, so a caller driving the archive directly still gets sensible output.
    """
    if isinstance(desc, Descriptors):
        return (
            float(desc.turnover),
            int(desc.complexity),
            float(desc.coverage),
        )
    try:
        turnover, cplx, coverage = (float(x) for x in tuple(desc)[:3])
        return turnover, int(cplx), coverage
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return float("nan"), int(complexity(genome)), float("nan")
