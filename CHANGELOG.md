# Changelog

All notable changes to NoGPU and its predecessor Panelary are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the major version is `0`, breaking changes land in a minor bump
(`0.4` → `0.5`).

Panelary is built on the foundations of [functime](https://github.com/functime-org/functime)
(Apache-2.0), which is actively maintained (v1.0.0, May 2026). Panelary reuses and credits
functime's feature-extraction and forecasting engine and adds a panel-first, leak-safe layer
on top — it interoperates with functime and Nixtla rather than replacing them.

**On names:** the project was published to PyPI as `polars-features` and imported as
`polars_features` through 0.1.7. Version 0.5.0 renames both to `panelary`. Entries for
0.4.0 and earlier keep the names that were true when they were written — see the note
above the 0.4.0 entry, and [MIGRATING.md](MIGRATING.md) for how to move.

## [Unreleased]

## [0.11.0] — Two-day panel forecasts with paired inputs

- Choose `stabilize="drivers"` on `ng.predict` or `PyraBoost` to combine a
  weekly regression across entities with a short CatBoost fit. Choose
  `"drivers_only"` for the same regression without trees.
- Pass `driver_pairs` to identify prices, promotions or other readings
  two steps apart. Both values must be available at the decision. Inspect
  each contribution with `predict_components`. Existing defaults stay fixed.

## [0.10.0] — Causal profiles and local model selection

- Inspect training histories with `ng.profile`. Check missingness, zeros,
  trend, periodicity and differences across entities at the decision cutoff.
- Compare forecasts, fills or supervised predictors using
  `policy="adaptive"`. Opt in separately for each call. Existing defaults
  and pinned Generation A models stay in place.
- Return a result with its replayable plan using `ng.run`. Adaptive plans
  include validation evidence, the chosen method and work counts.
- Cut raw tensors before inferring value types. Isolate training data from
  query types, hide category dictionaries and keep nanosecond workflow cutoffs.

## [0.9.0] — Explicit cutoffs and CPU options

- Reconstruct event revisions separately for every decision. Keep
  nanosecond publication times distinct and reject lossy clock comparisons.
- Estimate forecast ranges from completed historical errors. Compare
  persistence and two delayed forecast combinations explicitly.
- Fit a frozen ridge or small tree on released lags. Optional distillation
  uses forest predictions generated before each training block.
- Fill gaps from genuine observations, or score trailing windows against
  a fixed training history. Each entity has a separate history.
- Add training-only text features, compact token scoring and a diagnostic
  for repeated forest decisions. The nine automatic choices, their pinned
  A implementations and the core dependency list are unchanged.

## [0.8.1] — Replay a decision

- Filter raw records at the requested cutoff before inferring value
  columns. Only labelled training rows contribute to supervised profiles.
  Plans identify rows to score separately from rows used to train.
- When series end on different dates, reconstruct the revisions available
  at each forecast origin. Include each history in saved decisions.
- Replay detection and monitoring with calendar boundaries saved as JSON.
  Use `model_task` for an explicit regression or classification plan.

### Compare your own environment

Save the result of `ng.trace` before upgrading. Repeat the first two lines
with the same data after upgrading and compare the saved result.

```python
from nogpu import ng
result = ng.trace([3., 6., 4., 7., 5., 6., 4.] * 8, task="forecast", horizon=3)
import json
from pathlib import Path

record = Path("forecast-trace.json")
if record.exists():
    print(ng.compare(json.loads(record.read_text()), result))
else:
    record.write_text(json.dumps(result))
```

## [0.8.0] — NoGPU

- The distribution, import and repository are now `nogpu`. The earlier
  `panelary` distribution remains separate. [Move an existing project](MIGRATING.md).
- `from nogpu import ng` exposes automatic input detection and nine CPU
  models with explicit Generation A calls. A bare install can forecast.
- Inspect the visible history with `ng.inspect`. Use `ng.plan` and
  `ng.execute` to catch changes in the input, settings or installed model.
- Supervised decisions use released labels. Retrospective detectors reject
  live use. Replay historical decisions separately at each cutoff.

### Guides

- [Choosing a model](https://sovai-research.github.io/nogpu/user-guide/pyra/choosing/) compares three approaches per task, walks through a forecast replay and explains which generation names are available.

- [Repair a broken line, seven ways](https://sovai-research.github.io/nogpu/user-guide/pyra/repair/):
  recipes that put the `pn.pyra` models together to mend a missing, wrong, stuck, shaking,
  moved, cut-off or torn-off line. You can try all seven in your browser.
- The guides for finding changes, forecasting and watching a stream let you try the model
  in your browser.

## [0.7.0] — 2026-12-30

### Added — `pn.receipt`: what did that cost?

- `with pn.receipt():` prints the processor time of a block, what that time costs, and how
  quickly an A100 would have to finish to cost the same. The `pn.pyra` models get a line
  each. Prices are the default rate card of [NoGPU](https://nogpu.ai), or your own.
- The receipt ends with a link that opens it as a page on nogpu.ai. Panelary sends nothing:
  the numbers stand after the `#`, which browsers keep to themselves.
- A [guide](https://sovai-research.github.io/nogpu/user-guide/receipt/) on how to read
  it, and on what it does not see.

### Changed — docs

- The guides for filling gaps and spotting odd readings let you try the model in your
  browser.

## [0.6.0] — 2026-12-30

### Added — `panelary.pyra`: nine fast models for one CPU

- The models developed at [NoGPU](https://nogpu.ai) are now part of Panelary, under the same
  Apache-2.0 licence. On a panel, each is one call: `pn.pyra.impute`, `.cluster`, `.map`,
  `.forecast`, `.detect`, `.monitor`, `.change` and `.select`. The classes behind them
  (`PyraImpute`, `PyraCluster`, …) work on plain arrays and keep the fitted model.
- `PyraBoost` predicts a number or a class from a table, or from a panel whose outcomes
  arrive late. It has no published result yet.
- `pn.impute(method="pyra")` and `pn.select(method="pyra")`.
- Extras `pyra` (SciPy) and `pyraboost` (also CatBoost and pandas). Importing Panelary loads
  none of them.
- A [guide](https://sovai-research.github.io/nogpu/user-guide/pyra/) for each model: how it
  works, whether it sees the future, and when not to use it.

### Fixed — installation

- `panelary[all]` installs on macOS and Windows. It asked for the Polars GPU backend, which
  exists for Linux only.

### Fixed — `panelary.evolve`

- The search keeps its best formulas. The population is now sorted before the
  elites and the migrants are taken; before, both were the first rows of an
  unsorted list, so the best formula of a generation could be lost.
- `reset_every` works. The weaker half of the islands restarts from the best
  formula and new random ones, as documented; before, the setting did nothing.
- The noise bar holds for labels of several periods. The decoys behind
  `expected_max_under_null` had no memory, so with overlapping labels pure noise
  beat the bar almost every time. They are now the search's own formulas, moved
  in time.
- `polars>=1.33.0` is required. On older releases the evolve tests fail. A CI
  job now runs them on exactly the lower bound.

### Added — `panelary.evolve`

- `evolve_features(horizon=, mode=, library=)`. `horizon` is the length of the
  label in periods: it widens the purge between folds and blanks the last search
  labels that reach into the holdout. `mode="residual"` scores a formula on what
  it adds to the columns named in `library`.
- `TrialLedger.save`, `.load` and `.merge`, so that the number of trials can be
  counted over several runs. `EvolveResult.trials` holds the ledger of a search
  and `evolve_features(trials=)` goes on from an earlier one. Ledgers of other
  dates, targets, horizons or modes refuse to merge.

## [0.5.2] — 2026-12-21

- Fixed-effects transforms keep input row order when Polars runs the
  offset lookups in parallel. This keeps residuals aligned with the input.
- Panelary registers the Polars methods at startup and loads 14 analysis
  modules on first use. Public names and feature records are unchanged.

## [0.5.1] — 2026-12-21

- A zero share now contributes zero entropy on older Polars versions while
  still counting towards the size of the cross-section.
- Benford correlation reads the first nonzero decimal digit consistently
  across platforms. Correlation remains undefined (NaN) for uniform digit counts.

## First Panelary release on PyPI (0.5.0)

This upload includes the changes below since the September source milestone,
Polars 2 compatibility fixes, stable share entropy under prefix truncation and
a tested decision replay in the README.

### Added — forecast evaluation: Sharpe inference, forecast comparison, calibration, VaR/ES backtests

Every new test returns one `EvaluationResult` (vectorised over models, with a fixed
`EVALUATION_SCHEMA`, exported with `evaluation_table`), so results from different
tests stack into one evidence table, and `reference` always names the null
distribution actually used. The naive tests are wrong in known directions, and the
new ones are sized on published designs.

- **`sharpe_ratio_inference`** (i.i.d.-normal, i.i.d. non-normal, HAC, exact
  noncentral-t, studentized block bootstrap) and **`sharpe_ratio_test`**: Sharpe (or
  log-variance) difference tests of M strategies against a benchmark by the Ledoit–Wolf
  (2008) studentized circular-block bootstrap, computed as BLAS products on shared
  block-start counts (0.68–0.87 s for B = 1000, T = 5000, M = 1000), with Romano–Wolf
  across strategies and fold `boundaries`. On LW's designs at nominal 5% the
  Jobson–Korkie–Memmel test rejects 8.6–12.8% (kept only as a labelled baseline that
  always warns); the bootstrap rejects 4.9–6.3%. Plus `sharpe_block_length` (LW
  Algorithm 3.1) and `annualize_sharpe` (Lo 2002).
- **Forecast comparison**: `clark_west` (for nested models, where Diebold–Mariano
  rejects at most 2% at nominal 10%), `oos_r2`, `mincer_zarnowitz`,
  `pesaran_timmermann`, `encompassing_test`, `giacomini_white`, `fluctuation_test` and
  `one_time_reversal_test`, and the `loss_panel` adaptor. The Giacomini–Rossi critical
  values are simulated (200,000 paths, corrected for discrete monitoring;
  `benchmarks/gr_critical_values.py`), not copied from the paper, and cross-checked
  against Andrews' sup-LM values (8.88 vs 8.85 at 5%).
- **Luck versus skill**: `storey_pi0`, `luck_versus_skill` (Barras–Scaillet–Wermers),
  `alpha_bootstrap` (Fama–French 2010 joint dates, which holds 4.0% under an omitted
  common factor where the Kosowski et al. residual scheme rejects 16.7%), and
  `evolve.significance_hurdle` (Harvey–Liu–Zhu t-hurdles).

- **`corp_reliability` / `CORPResult`**: CORP reliability diagrams (PAV isotonic
  recalibration, ties pooled) with the exact MCB − DSC + UNC score decomposition
  (Brier, log, squared error) and consistency/confidence bands: the stable
  replacement for binned ECE. On the docs example binned ECE ranges 0.0152–0.0381
  across 5–50 bins; CORP gives one MCB. Optional numba PAV kernel, bitwise-identical
  to its pure-Python twin. **`murphy_diagram`**: exact Murphy diagrams for quantiles,
  expectiles/means and probabilities.
- **VaR/ES backtests**: `exceedances`, `kupiec_test` (exact binomial),
  `christoffersen_test` (exact Monte Carlo null), `dynamic_quantile_test` (asymptotic
  or Monte Carlo), `acerbi_szekely_test` (Z1/Z2 with `PredictiveSpec`), `fz0_loss`,
  `qlike_loss` and `var_backtest` (one evidence table; `var_convention` required).
  At T = 250 and 1% the asymptotic Kupiec test rejects 9.6% at nominal 5% and the
  exact one 4.0%; asymptotic DQ rejects 9.3%, Monte Carlo DQ 5.1%. Statistical
  evidence, not a regulatory determination.
- **`energy_score`** (exact, direct, sliced; fair variant) and **`variogram_score`**
  (optional numba kernel), with propriety tests.
- User guides "Forecast Evaluation & Sharpe Inference" and "Calibration & Risk
  Backtests".

### Added — `covariance`: as-of covariance, market state and cross-sectional distribution

`panelary.covariance` (lazy: `import panelary` does not load it) estimates the
entity × entity covariance of a return panel **as of each date** from a trailing
window, for 50 to 5,000 assets, without ever materialising an N × N matrix per date.

- **`estimate`** returns a diagonal-plus-low-rank `CovEstimate` (`solve`, `inv_quad`,
  `logdet`, `cond`, `gmv_weights`, `risk`, `corr`, `subset`, `to_dense`) from the
  min-side Gram matrix. Methods: QIS (default, in correlation space), LW2020,
  Ledoit–Wolf to identity / diagonal / constant-correlation / single-index, OAS,
  Marchenko–Pastur clip / targeted / detone, a factor model and the sample
  covariance. A singular estimate raises on `solve` rather than pseudo-inverting.
  Ledoit–Wolf matches sklearn to 1e-12.
- **`rolling`** (a lazy as-of `CovarianceSeries` with `.at(date)`), **`market_state`**
  (absorption ratio, eigenvalue shares, effective rank, MP signal count, market-mode
  localisation), **`market_loading`**, causal **`turbulence`**, and the `MarketState` /
  `Turbulence` transformers. Every value is prefix-invariant at `tol=0`, including
  when names list later.
- **`avg_correlation`** (exact, and Pollet–Wilson with an O(N) path on stable
  universes), **`common_idio_vol`**, **`kelly_jiang_tail`** / **`kelly_jiang_beta`**,
  **`xs_wasserstein`** and **`avg_skewness`**, with `group=` variants that use each
  name's label as of the date.
- **`.xs.dispersion`**, **`.xs.tail_index`** (Hill), **`.xs.up_share`** and
  **`.xs.entropy`**: per-date cross-sectional summaries, registered as `xs_*`.
- User guides "Covariance & Market State" and "Cross-Sectional Distribution", and
  `benchmarks/bench_covariance.py`.

### Added — label weights, event sampling, bars and bet sizing

- **`panelary.weights`**: `spans`, `concurrency`, `average_uniqueness`, `effective_n`
  (the honest sample size of an overlapping-label panel), `return_attribution`,
  `time_decay`, `class_weights`, `attach` (global, for the final refit only) and
  `FoldWeights` (recomputed per fold from the training labels only; raises on an
  under-purge). `cross_validate(sample_weight=, score_weight=)`, also on
  `validate.cpcv` and `validate.purged_kfold`; `cpcv_splits(t1=)` and
  `walk_forward_splits(t1=)`.
- **`panelary.sample`**: `sequential_bootstrap` (exact and `uniqueness_iid`, pooled or
  per entity; 85–127 ms at 100k labels with numba), `SequentialBagging`,
  `cusum_filter`, `tick_rule`, `bars` (tick / volume / dollar; fixed or adaptive;
  completed bars only, stamped at their last tick) and `imbalance_bars` (imbalance
  and run bars with clamped expectations).
- **`label.trend_scanning`** (recursive-residual horizon sweep, ~1e-11 relative to
  exact OLS; `t1` is the information end and tail rows are `censored`),
  **`.ts.trend_scan`** (the causal look-back feature), **`label.excess_over_median`**
  and **`label.quantile_label`**.
- **`panelary.sizing`**: `bet_size`, `average_active`, `discretize`, `sigmoid_w`,
  `sigmoid_size`, `target_position`, `inverse_price`, `limit_price`.
- `triple_barrier(vol=)` and `factor.forward_return(end_time=)`.
- User guides "Label Spans & Weights" and "Trend Labels, Bars & Bet Sizing".

### Added — OHLC volatility, spreads, liquidity and realized measures

- **`econ.features.range_volatility`**: Yang–Zhang (default), Garman–Klass with
  overnight, Rogers–Satchell, Garman–Klass, Parkinson and close-to-close, trailing
  and leak-safe, with an invalid-bar policy, a `*_n_valid` column and an optional
  discrete-monitoring correction (exact for Rogers–Satchell). Yang–Zhang stays the
  default: the alternative was more than 5% better in only 2 of 13 regimes.
  `ohlc_variance_terms` exposes the per-bar terms.
- **`econ.features.ohlc_spread`**: EDGE (Ardia, Guidotti & Kroencke 2024),
  Corwin–Schultz and Abdi–Ranaldo spreads. EDGE matches the reference `bidask`
  package at every index, including with missing data.
- **`price_impact`**, **`pastor_stambaugh_gamma`**, **`zero_return_share`** and
  **`fht_spread`**.
- **`intraday_realized_measures`**: one row per (entity, session), stamped at the
  close: RV, subsampled RV, BV, MedRV, MinRV, realized semivariances, signed jump
  variation, RQ, TPQ, MedRQ, jump z and the C/J split, plus the noise-robust Parzen
  realized kernel, TSRV and pre-averaged RV (within 1% of the true variance at
  5-second sampling where plain RV is +94% to +935%).
- **`HARModel(spec="harq" | "shar" | "har_cj", insanity_filter=...)`**, fitted on the
  training fold; **`rough_hurst`** (noise-corrected variogram Hurst exponent) and
  **`RFSVForecaster`**.
- **`.panel.rolling_vol`**, the honest name for the trailing rolling standard
  deviation (see Deprecated).
- User guides "OHLC Volatility & Liquidity" and "Realized Measures & Rough
  Volatility"; benchmarks in `benchmarks/ohlc_vol/`.

### Added — shared internals

`_internal/_special.py` is the one home for normal, digamma/trigamma, log-gamma,
incomplete-beta and Student-t functions (the old private copies re-export it, so
results are bit-identical). `_internal/_jit.py` is the one lazy numba dispatch
(`cache=True`, `error_model="numpy"`, no `fastmath`), with `force_numpy()` and a
bitwise parity check; every new kernel has a numpy twin. `core/_schedule.py`
(`Schedule`, `Refit`) is the shared start-anchored refit schedule: end-anchored grids
are refused because they need data from after the date. `psd_repair` moved to
`_internal/_linalg.py`, with the old import path kept.

### Added — `leakage`: a point-in-time compiler, and a price for what leaks

Two tools, one package. `causalize` **prevents** leakage; `borrowed_accuracy`
**measures** it. They ship together because the metric is the compiler's test
suite: a rewrite that is genuinely point-in-time scores zero borrowed accuracy,
and one that does not score zero was not a rewrite. The subpackage is
`panelary.leakage` rather than `panelary.causal` because that verb is already
taken by the causal-inference pillar. Pure NumPy + Polars, eagerly imported —
it pulls in no optional dependency.

- **`audit` / `causalize`** — the compiler. It serialises a Polars expression to
  its tree (`Expr.meta.serialize(format="json")`), classifies every node against
  a rule table keyed by qualified node kind, rewrites the forward-reaching ones
  into expanding-window equivalents, and reads the mutated JSON back with
  `pl.Expr.deserialize`. A backward fill becomes a forward fill; a centred
  rolling window becomes trailing; a whole-column aggregate becomes a cumulative
  one. `audit` returns a `CompileResult` of `Finding`s and changes nothing;
  `causalize` returns the repaired expression or raises `LeakageRefused` with
  that same result attached. Both take the panel keys as `time=` / `entity=`;
  rewrites are applied bottom-up, and the walker recurses only into the payload
  keys a matching `Rule` declares as children, so an options dict can never be
  mistaken for a node.
- **`borrowed_accuracy`** — the metric. Run a pipeline twice: permissively, with
  every `Component` fit once on everything, and point-in-time, with each one
  refit per fold on training rows only. The gap is the accuracy *borrowed* from
  data the method will not have at prediction time. Ablating one component at a
  time cannot attribute it — two components can be individually harmless and
  leak badly together — so the attribution is the exact Shapley value of the
  game `v(S) = score when exactly S runs permissively`, computed over every one
  of the `2^k` subsets. Nothing is sampled, so `sum(attribution) == total`
  (Shapley efficiency) and the result is a decomposition rather than a pile of
  ablations. The module is deliberately just the combinatorics: the caller
  supplies `evaluate(selection) -> float`, and it never fits a model, touches a
  frame, or decides what "permissive" means. `k` is capped (`max_components`,
  default 12 — 4096 evaluations) and refused above it rather than quietly taking
  exponential time.
- **`Pipeline.audit()` / `Pipeline.causalize()`** front the compiler at the
  pipeline level. A step opts into expression-level auditing by implementing
  `leakage_exprs()` (and `with_leakage_exprs()` to accept the rewrite); a step
  that does not is audited from its declared `panel_safe` / `leakage_safe`
  attributes instead, which is a weaker check and is reported as such.
  `audit` returns a `PipelineAudit` of per-step `StepAudit`s; `causalize`
  returns a **new** `Pipeline` and never mutates the original, and fails closed
  rather than handing back a partially-corrected object.
- **`.over(entity)` carries no `order_by`.** The serialised tree made this
  visible: Polars' `Over` node stores no time order, so every "within-entity"
  operation in the library — ours included — is correct only if the frame
  happens to be sorted. `AGENTS.md` has always stated that precondition and
  nothing enforced it. The compiler injects `order_by=time` when the `time` key
  is given and refuses when it is not, rather than assuming sortedness.

**Limits, stated plainly.**

- v1's rule table knows 39 node kinds, and exactly **ten of them carry a
  rewrite**: the seven whole-column aggregates that become cumulative
  (`mean`, `sum`, `min`, `max`, `std`, `var`, `count`), the backward fill
  strategy, the centred rolling window, and the `.over` that gains an
  `order_by`. The other 29 are classify-only — safe leaves like `Column`,
  `Cast` and `BinaryExpr`, and refusals like `Rank`, `Interpolate`, a negative
  `Shift`, a reversed `CumSum` and `EwmMean`. Everything not in the table is
  refused, not approved. This is a rule table, not a verifier for arbitrary
  Python.
- The serialised expression tree is **not** a stable public Polars API; Polars
  promises nothing about it across versions. The rule table is therefore pinned
  to the Polars minors it has been tested against — 1.44 today — and the
  serialise/deserialise round trip runs on every call, even when nothing is
  rewritten, so format drift surfaces as a loud error naming the tested versions
  rather than as a silently unrewritten expression. A format change costs you
  refusals, never a silent pass.
- `map_batches` and `map_elements` are opaque and are **always** refused. The
  escape hatch is the operator registry: a `FeatureSpec` already carries
  `panel_safe` / `leakage_safe`, so a registered op is a trusted leaf. That is
  what stops the compiler refusing Panelary's own `map_batches`-based operators.
- Rewrites that are causal but not numerically identical to the original — an
  expanding quantile is not the global quantile — are **off by default** and
  require `allow_approximate=True`. A rewrite should not silently change
  results.

### Added — safety metadata that names its usage, and the verifier it was missing

The registry held 56 `FeatureSpec`s and every one of them declared
`leakage_safe=True`. Nothing verified any of them: `assert_no_lookahead` appeared
28 times across `tests/` and not once over the registry. And for most of the 56
the claim was not well-formed to begin with, because `leakage_safe` on its own
answers a question that has no boolean answer — *safe evaluated how?*

- **`FeatureSpec.safe_scope`** names the usage under which `leakage_safe` is
  claimed: `"rowwise"` | `"window"` | `"unspecified"` (`VALID_SAFE_SCOPES`). All
  42 `.ts` operators are `series -> scalar`. Fed a completed window — which is
  what `extract_features` does with them — such an aggregate is exactly causal.
  Written the way the expression namespace invites it is not:

  ```python
  pl.col("x").ts.count_above().over("ticker")
  ```

  `.over` does not window anything. It computes the aggregate over the entire
  partition and broadcasts that one number back to every row, so the row at `t=0`
  carries a statistic computed from observations that had not happened yet. On a
  single entity's series of 24 normal draws, `count_above()` (the percentage at or
  above `0.0`) reports **58.33** at `t=0` over the first 12 rows and **45.83** at
  `t=0` over all 24. Nothing about the first 12 rows changed; twelve more arrived
  after them and the value the model would have read moved 12.5 points.

  Same code, two verdicts, and a boolean cannot express that. `"rowwise"` means
  safe evaluated at every row, so `.over(...)` is fine; `"window"` means safe only
  as a summary of an already-delimited window, and broadcasting per-row is a
  look-ahead *by construction* — provable from the shape, so no test is required
  and none should be trusted to find it. All 56 specs now declare a scope: `.ts`
  ×42 `window`; `.xs` ×7 and `.panel` ×3 `rowwise`; `.factor` split two and two
  (`forward_return` and `portfolio_sort` are `window`). `"unspecified"` stays the
  field's default so third-party specs keep working.

  **No operator changed and none of them was wrong.** What changed is that
  "`ts.absolute_energy` is leakage-safe" is no longer a sentence the metadata lets
  you write with the usage left out.

- **`panelary.testing.assert_prefix_invariant`** — the second verifier, and the
  one that was missing. `assert_no_lookahead` perturbs future *values*; it leaves
  the future *row count* untouched. Anything derived from `len(x)` — a window,
  threshold, lag order, normalisation constant, or a whole-series aggregate
  broadcast back over the entity — is therefore bit-identical under any
  perturbation and passes silently. Hard invariant 1 of the build contract
  (`f(x[:T])[t] == f(x[:T+k])[t]`) has been stated in `AGENTS.md` since the
  contract was written and had no assertion behind it at all. This one truncates
  the panel to `time <= cut`, re-runs, and requires the surviving rows to match
  the full-panel run; several cuts are tested by default, because one prefix
  length can agree with the full panel by coincidence.

  **Neither assertion subsumes the other.** The `count_above` expression above
  passes `assert_no_lookahead` and fails `assert_prefix_invariant`: no future
  *value* reaches row 0 — the statistic is a count, and the offending observations
  were above the threshold before and after being shifted by a million — while the
  future *row count* does. Perturbation catches value-dependence, prefix
  invariance catches length-dependence, and a new operator wants both.

- **`tests/test_registry_conformance.py`** — the declarations are now checked
  rather than asserted. It parametrises over `registry.all()`, so a newly
  registered operator is covered the day it lands rather than the day someone
  remembers it. Every spec must declare a scope; a `"scalar"` `output_shape` may
  not be `"rowwise"` (proved from metadata, no data involved); every `"rowwise"`
  spec must survive **both** verifiers; and every `"window"` spec must be
  demonstrably *not* prefix-invariant when broadcast per row, so the label cannot
  degrade into a rubber stamp. The provenance/licence check reuses
  `registry.audit()` rather than reimplementing it.

  The suite is explicit that **a passing `assert_no_lookahead` is never treated as
  evidence of safety** for a scalar aggregate: on any given probe panel some
  statistics are simply degenerate and pass vacuously. Failures are evidence;
  passes are not. The row-safe side of the ledger is carried by the structural
  rule, which no choice of data can flatter.

  Two limits worth stating. The 56 specs above are the catalogue registered by
  `import panelary`; importing `panelary.evolve` adds a further 52 in an `evolve`
  namespace, and the suite covers those too. And the new prefix-invariance check
  found a real one on its first run: `panel.frac_diff`'s warm-up length is
  `min(width - 1, n - 1)`, and that `n` is `len(x)`. On a 200-step random walk
  with `d=0.4`, row 50 is `3.8109289036087635` when computed on the first 51 rows
  and `null` when computed on all 200 — the same row of the same series, reverting
  to null because rows arrived after it. That is a deliberate design decision in
  tension with hard invariant 1, not a typo, so it is written up for an owner in
  `plans/done/fracdiff-warmup-decision.md` rather than silently changed here.

### Added — point-in-time evidence: an as-of join, calendar embargo, serialisable audits

The four things the first caller needs.

- **`asof_join`** (`panelary.core.asof`, also `PanelFrame.asof_join` and `pn.asof_join`)
  — the bitemporal join, and the package's first bitemporal concept. Each row
  `(entity, t)` gets the newest period *as it was known at t*: vintages with
  `knowledge_time + lag <= t` and `event_time <= t`. A restatement is invisible before
  it was published and never displaces a newer period. Order-independent, keeps the
  caller's row order, and fails closed on null keys, conflicting duplicate vintages and
  Date/Datetime or time-zone mismatches.
- **Calendar embargo and purge.** `PurgedKFold`, `CombinatorialPurgedCV` and the
  positional splitters in `validation` take `embargo` / `horizon` as a `timedelta`, a
  Polars duration (`"5d"`, `"1mo"`) or business days (`"5bd"`, `BusinessDays(5,
  holidays=...)`), applied to the real time values. Integer specs give byte-identical
  folds, checked against a frozen copy of the old algorithm.
- **`leakage.audit_features`** sweeps a named feature set in one call and returns a
  `FeatureSetAudit`. `to_dict()` / `to_json()` on `CompileResult`, `Finding`,
  `FeatureSetAudit`, `PipelineAudit` and `StepAudit` are byte-deterministic across
  processes and hash seeds and carry `schema` and `produced_by`, so a finding can become
  report evidence without a translation layer.

### Added — do-Shapley: seeds, sampling, and refit Shapley for feature groups

`borrowed_accuracy` is now named for what it is: an interventional (do-)Shapley value
whose coalitions are executed, not estimated (Jung et al., ICML 2022).

- **Replicates.** `evaluate` may return one score per seed; each seed is solved exactly,
  the headline is the mean (so it still sums to the total), and the report adds the
  median and range per stage. The leakage table's Shapley section now covers nine seeds
  instead of one — and the single seed it used to publish was the *lowest* of the nine.
- **`method="permutation"`** lifts the 12-component limit, opt-in only: antithetic
  pairs, at most `M(k−1)+2` evaluations, efficiency kept, a standard error per stage.
  "Group your components" is still the first suggestion in the refusal.
- **`select.refit_shapley`** values feature groups or data sources by refitting through
  a purged splitter, with common random numbers across coalitions. Redundant groups
  split their credit instead of both scoring zero; seeds, a per-fold breakdown and
  `base_features` are supported.
- `BorrowedAccuracyReport` and `RefitShapleyReport` gain `to_dict()` / `to_json()`.

### Added — `quality`: the panel checks every operation already assumed

`panelary.quality` is the data-integrity gate that runs before anything is fitted
(distinct from `validation`, the statistical layer). `PanelValidator` /
`validate_panel` check unique `(entity, time)`, per-entity time order (measured with
`PanelFrame.is_sorted_per_entity`, never trusted), gaps against the panel's own
calendar, history and coverage, and `ColumnContract`s. It also asks two questions no
schema library does: does a fitted transform's state derive only from train rows
(fit-panel provenance plus a counterfactual refit), and does a near-duplicate cluster
straddle the split? Rows split dataframely-style into `valid` / `invalid`; impacts are
fail / warn / off. `quality_report` profiles null %, duplicate %, constant columns and
dtype drift. Every result has a byte-deterministic `to_json()` and `to_evidence()`.
Also reachable as `df.panel.validate()` / `df.panel.quality_report()`. Pure NumPy +
Polars; `dataframely` is an optional `schema` extra.

### Added — `clean`: dedup before the split, and cleaning that learns only from train

`panelary.clean` is the input-integrity stage. `Deduplicator` removes exact and
near-duplicate rows (MinHash, C-MinHash, SimHash; LSH plus exact verification)
panel-globally and point-in-time: a row goes only if it copies an *earlier* row, so no
near-duplicate pair can straddle a split built afterwards. (The plan's "one canonical
row per connected component" was not adopted: a later row can bridge two earlier
clusters and change which survive, which is a look-ahead.) `SplitAwareCV`,
`purge_near_duplicates` and `assert_no_straddle` enforce the same guarantee per fold.
`Canonicalizer` normalises strings and learns canonical spellings from train only;
`Survivorship` / `golden_records` merge clusters; `OutlierCleaner` fits MAD / IQR / z /
quantile bounds on train and runs causal Hampel and rolling filters; `EntityResolver`
maps vendor ids onto one entity and never merges ids first seen at transform. Also
reachable as `df.panel.dedup()`. Pure NumPy + Polars; `rapidfuzz` is an optional
`fuzzy` extra. `preprocessing.reindex(drop_duplicates=True)` now routes through it,
with unchanged output.

### Added — `shape`: a shape algebra whose axis is the leak contract

Transforms declare an intent (compress / lift / factorize / sketch) and an axis
(feature / time / entity); the axis decides `panel_safe` / `leakage_safe`, and
`ShapeTransform` refuses a class whose declaration contradicts it. Time-axis transforms
(`PAA`, `Spectral`, `Delay`) are trailing by default and bit-identical under truncation;
`flavour="whole_series"` is an explicit opt-in keyed by entity and `leakage_safe=False`,
and stays out of the registry. Pure numpy: `RandomizedPCA`, `SparseRandomProjection`,
`SRHT`, `CountSketch`, `FrequentDirections`, `ColumnSubset` / `CUR` (real columns),
`PartialTucker`, and a date-to-date Procrustes-aligned `CrossSectionalRandomizedPCA`.
Every fitted transform has `explain()`; `plan()` refuses an oversized step before it
allocates. Reachable via `pn.reduce(method="rsvd"|"sparse_rp"|"srht"|"id"|"cur"|"paa"|
"spectral")` and `pn.features(method="delay"|"spectral")`; `PanelPCA` / `PanelSVD` gain
`backend="numpy"` (the default stays sklearn, whose `"auto"` solver is still the fastest
on tall panels) and `PanelRandomProjection` gains `method="sparse"|"srht"`.
`build_tensor` moved to `panelary.shape` (still importable from `cluster`). Wave 1 of the
build contract; Wave 2 (DWT, incremental PCA, SSA, DMD, STFT) is not yet built.

### Added — `embed`: leak-safe numerical embeddings for panels

One fixed-width vector per (entity, date), from strictly trailing windows or per-date
cross-sections; pure NumPy + Polars. `QuantEmbedder`, `RandIntC22` (catch24 over random
intervals), `HydraEmbedder` and `TensorSketch` carry no fitted state — `fit_is_empty =
True` is enforced (fitting on disjoint data must give byte-identical state), not
documented. `RandomFourierFeatures` always keeps direct links and uses a past-only
bandwidth; `EmbeddingCompressor` (`srp|pca|svd|none`) dispatches to `panelary.shape`
rather than reimplementing it; `PreValidatedRidge` refuses `alpha=0` and warns when
P > T; `CrossSectionalEmbedder` refuses to emit unaligned per-date components (`align=`
is required). Guardrails: `reversal_check`, `mechanical_baseline`, `naive_baselines`,
`null_panel`, `baseline_report`. Outputs are `pl.Array(Float32)`; state serialises to
`.npz` without pickle. Every leak and prefix test pairs the transform with a
deliberately leaky variant that must fail it. Accuracy benchmarks (probe AUROC, k-NN
recall, transfer) are not yet measured.

- **`catch22_batch`** — the 22 catch22 features over an `(n_windows, L)` array in one
  vectorised pass: ~11,500 windows/s at L=128 against ~240 for the scalar path (the plan's
  "10.2" was stale). The scalar functions now wrap it. The ACF uses `re² + im²` instead of
  `f * conj(f)`, whose rounding depended on a row's position in the batch, so continuous
  features can differ from 0.5.0 in the last digit.
- **`CausalMiniRocket`** — MiniRocket-PPV made point-in-time: 84 fixed kernels convolved
  left-only, PPV/MPV as trailing or expanding means of a per-entity cumulative sum, ~500
  permuted biases fitted only on the rows `fit` sees. On the S&P 500 panel, the exact
  two-channel Shapley split of what the leaky form borrows puts nearly all of it in
  whole-series pooling (median +0.120 rank IC) and almost none in bias fitting — the
  reverse of the plan's guess. See `docs/benchmarks/prefix-safe-rocket.md`.
- **`CrossRocket`** — a fixed, seeded bank of permutation-equivariant operators applied
  across entities at each date (median-deviation and rank thresholds, value-defined
  subsets, peer baskets from strictly trailing correlations); stateless and causal at each
  date. Its benchmark reports the null plainly: on one year of S&P 500 data no fitted
  design has a positive rank IC; on a planted peer-relative signal it matches handcrafted
  features. See `docs/benchmarks/cross-rocket.md`.

### Added — `depend`: nonlinear dependence with a p-value you can trust

Chatterjee's ξ (directional), Hoeffding's D, bias-corrected distance correlation
(exact `O(n^1.5)` univariate path), Gaussian-copula and KSG mutual information,
RFF-HSIC, GCM / CODEC / FOCI, transfer entropy and tail dependence — pure NumPy +
Polars, clean-room from the papers. The coefficient is the easy half; the null is the
product. On two *independent* AR(0.95) series the i.i.d. ξ null rejects 55% of the
time at nominal 5% (asserted in `tests/test_depend_calibration.py`). `null="auto"`
applies a tested policy instead: persistent series get a block null sized for
dependence tests (`pair_block_length`; the Politis–White length measured 8.2%), panels
a `common-time` null that permutes whole dates jointly (per-entity shuffles measured
55–86% type-I under common factors; common-time 6.7%). Plus `feature_screen` and the
leak-safe `ScreenSelector`, Romano–Wolf lag scans, batched dependence matrices,
`devol=` reported side by side with the raw number, and `.ts.rolling_xi` /
`rolling_dcor` / `rolling_tail_dep` / `rolling_gcmi` as prefix-invariant features.
Zero new dependencies. Not yet built: `tau_star`, `hsic_lasso`, `rcit`, and the
`select.mrmr` upgrade.

### Added — `synth`: seeded synthetic panels with planted ground truth

The prior half of the PanelPFN plan, and the fixture the leakage suites hand-roll.
`generate_panel(config, seed=...)` draws a long panel whose messy properties are all
dials — regime-switching factors with stochastic volatility, Student-t shocks, clusters,
entry and exit, asynchronous schedules, informative missingness, reporting lags,
revisions, structural breaks — and returns it revised, as first observed, and as
bitemporal `vintages` (`entity`, `event_time`, `knowledge_time`, `value`), the shape
`asof_join` consumes. `GroundTruth` plants one signal with a known lag and coefficient;
`check_planted_lag` flags a feature that carries it earlier than a causal one could
(`shift(-1)` caught, `shift(1)` passes). Byte-identical per seed on a given platform
and prefix-consistent in `T` and `N`. CAFE turned out to be an imputer, not a sampler,
so none of it is reused.

### Fixed

- **`evolve_features` scored formulas against targets in a different row order.**
  The evaluator sorted rows by (time, entity) and the compiler returned them by
  (entity, time), paired by position, so the search could not find a real signal
  (`cs_rank(signal)` scored an IC of 0.016 instead of 0.262). Values are now matched
  to targets by row, and results no longer depend on `sort=` or input order.
- **`evolve`'s held-out check failed with an `IndexError`** (reported as "HOLDOUT
  FAILED") whenever the label had a null tail, which every `forward_return` label
  has. Only Polars errors are now caught, recorded as `holdout_error` with a warning.
- **`evolve.TrialLedger.summary` failed real signals.** Its null bar came from the
  trials' own score variance, which rises with any real signal, and its DSR mixed
  scales. Both are now calibrated on decoys (`EvolveConfig.noise_features`, now
  used), and held-out scores use the search's sign orientation. The planted signal
  now reads SIGNAL in 30 of 30 seeds (was 25).
- **`triple_barrier` reported truncated labels as resolved (B1).** A new `censored`
  column flags rows whose vertical barrier runs past the data.
- **`fixed_horizon` had its own unguarded negative shift (B2).** It now goes through
  `factor.forward_return`.
- **`preprocessing.resample` stamped each window at its left edge (B3)**, so a value
  stamped `t` held data up to `t + freq`. See Changed.
- **A null `t1` at a test time never purged (B5).** It now warns; folds are unchanged.
- **`.panel.rs_vol` was documented as Rogers–Satchell (B6)** but has always been a
  rolling standard deviation. See Deprecated.
- **`econ.demean` gave levels with no observation an offset of 0 (B4)**, so imputed
  cells that could not be identified were silently filled. They are now NaN.
- **`pn.evolve` raised `AttributeError`** until `import panelary.evolve` (B11).
- **`PurgedKFold` / `CombinatorialPurgedCV` and `cross_validate` raised on every
  Date/Datetime time column** under polars 1.44.
- **`detect` docstrings** disagreed on four measured figures; they now agree with
  recomputed values.
- The Student-t tail probability used by the forecast tests returned 1.0 for a NaN
  statistic; it now returns NaN.
- **`sliding_window_split` trained on future data.** `cross_validation`'s
  sliding splitter computed its training offset as
  `pl.len() - cutoff - window_size`. When the window exceeded the history
  available before the first test block that offset went negative, and a
  negative Polars slice offset counts back from the *end* of the group — so the
  earliest folds trained on rows that came *after* their own test block. On a
  20-step panel with `test_size=2, n_splits=5, step_size=3, window_size=10`,
  fold 0 tested `t=6..7` and trained on `t=16..19`. This violated the
  `panel_safe` contract in a public splitter and was untested: the existing
  leakage suite only exercised the panel-aware variants. The window is now
  clamped at the start of history. Expanding-window slicing is unchanged.
- **`assert_no_lookahead` reported NaN-vs-NaN as a look-ahead leak.** The
  numeric comparison was `(base - pert).abs().fill_null(0.0) > tol`. In Polars
  null and NaN are distinct, `fill_null` does not touch NaN, and NaN orders
  *above* every float — so `NaN > tol` is `True` and two identical NaNs were
  reported as a difference. Any transform that legitimately produces NaN was
  flagged: a causal expanding min-max scaler emits `0/0` at each entity's first
  observation, and the verifier called it a leak.

  The consequence is worse than a noisy false positive, because the assertion is
  load-bearing in the *negative* direction too. `tests/test_leakage_rules.py`
  proves every rewrite rule empirically by requiring the leaky expression to
  **fail** `assert_no_lookahead` and the rewritten one to pass; a NaN anywhere in
  the leaky output satisfies the first half for the wrong reason. A rule whose
  "leaky" form never actually leaked could have been certified on that evidence.
  The four missing-value cases are now decided explicitly — null-vs-null and
  NaN-vs-NaN are equal, null-vs-NaN and NaN-vs-number are mismatches — and `tol`
  applies only where both sides are ordinary numbers. `assert_no_train_test_leak`
  shares the same comparison and is fixed with it.
- **`panelary.metrics.multi_objective` was unreachable.** It had its own
  documented API page while `hasattr(pn.metrics, "multi_objective")` was
  `False`. Now re-exported, with `Metrics`, `score_forecast`, `score_backtest`
  and `summarize_scores` available from `panelary.metrics` directly.
- **The shipped `xs.pyi` stub hid five of seven `.xs` methods.** The package
  ships `py.typed`, so `pl.col("ret").xs.zscore()` — documented and carrying a
  FeatureSpec — was a type error for every user. `rank` also declared
  `column: str` where the runtime takes `columns: str | Sequence[str]`. The
  stub is regenerated from the runtime signatures and `tests/test_namespace_stubs.py`
  now fails the build on drift.
- **`make typecheck` could not run on Python 3.12+.** `python_version = "3.10"`
  also selects mypy's parser, which then rejects numpy's own PEP 695 stubs and
  aborts before checking anything. CI hid this by pinning 3.10 for that job
  while the package supports 3.10–3.13.
- `tests/test_dependency_drift.py` silently collected **zero** tests on the
  three Python 3.10 CI legs: its `pytest.importorskip("tomli")` sat at module
  scope and `tomli` was declared in no extra. Now in `dev`.
- Two stale entries in CI's bare-core `--ignore` list. `tests/test_plotting.py`
  guards itself with `importorskip`, and `tests/test_cross_validation.py`
  imports no optional dependency — dropping it restores 264 tests of bare-core
  coverage. `pytest --ignore` accepts a non-existent path silently, so
  `tests/test_ci_guardrails.py` now asserts every listed path exists.
- A `See Also` in `core/model_selection` claimed its splitters "thinly wrap"
  the `cross_validation` originals. They do not — they are a separate
  implementation on a different axis. Only the fold schedule, which is provably
  identical, is now shared via `_walk_forward_cutoffs`.

### Changed

- **`validation.romano_wolf` uses a suffix-max stepdown**: O(B·S) instead of
  O(B·S²), bitwise-identical output (0.81 s → 5 ms at S = B = 1000).
  `benjamini_hochberg` accepts `pi0=` (adaptive BH); the default is unchanged.
- **`assert_no_lookahead`, `assert_prefix_invariant` and `evolve.assert_causal` check
  eight cut points by default** (a consecutive pair at 20/40/60/80% of the time axis)
  instead of one or three. A period-average leak passed the old single cut but fails
  at 200 of 249 cuts. New `cuts=` argument; no existing feature was flagged.
- **`preprocessing.resample` takes `label="left" | "right"`.** Omitting it keeps the
  left-edge stamp and emits a `FutureWarning`; the default will become `"right"`.
- **`label.fixed_horizon` warns on an irregular time grid** (for example weekends on
  a business-day panel) and keeps its previous output; `allow_gaps=False` raises.
- **`label.triple_barrier` appends a `censored` column.** `label`, `ret` and `t1` are
  unchanged.
- **The `t1` purge is 46–239× faster**, with byte-identical folds.
- `daily_realized_measures` shares its per-day expressions with
  `intraday_realized_measures`; its output is bitwise unchanged.
- `reduce.bai_ng` delegates to `_bai_ng_from_spectrum`, with the same results.
- `pn.covariance` and `pn.evolve` are lazy submodules; `weights`, `sample` and
  `sizing` are eager (together about 5–13 ms of import time).
- **`frac_diff`'s warm-up is prefix-invariant.** A row is null iff it lacks a full
  trailing window, so a series shorter than the kernel is now all-null. It used to
  return one truncated-kernel value that turned back into `null` as the series grew —
  the exact violation of hard invariant 1 that `assert_prefix_invariant` found (see
  `plans/done/fracdiff-warmup-decision.md`). If you relied on that partial value, the
  honest replacement is a shorter kernel (a larger `threshold`).

- **`PanelFrame` now says something about row order instead of assuming it.**
  `panel_safe` reads "`.over(entity_col)` on a *time-sorted* panel", and the
  second half was never enforced: `.over(entity)` serialises with
  `order_by: null` and takes each entity's rows in whatever order they sit in the
  frame. A shift, a rolling window or an expanding aggregate on a panel that came
  back from a join, a `group_by` or a multi-row-group parquet read is therefore
  not an error — it is a plausible wrong number. `is_sorted_per_entity` and
  `sort_panel` existed, were opt-in, and nothing called them.

  Three additive layers, plus a fix that needs none of them. **Track:**
  `PanelFrame.sortedness` is an O(1) flag (`"unknown"` / `"time"` / `"panel"` /
  `"unsorted"`) that `sort_panel` sets, `mark_sorted` promises, and
  order-preserving operations carry forward. **Verify:** `assert_sorted()` (or
  `PanelFrame(..., check_sorted=True)`) measures the real order once and caches
  it — this stays opt-in because measuring materialises and `PanelFrame` is lazy
  on purpose. **Warn:** the first within-entity operation on a panel of unknown
  order emits a `PanelOrderWarning` naming the four ways to make it stop. It
  warns rather than raises because silently reordering a caller's rows, and
  rejecting frames the library accepted yesterday, are both breaking changes.

  The fourth way is the actual repair and needs no flag: `panel.within_entity(expr)`
  pins `order_by=time_col` into the window, so the result is correct whatever
  order the rows are in and nobody's rows move. New code should prefer it to a
  bare `.over(entity_col)`.

- **Internal layout only — no public import path changes.** The loose private
  top-level modules were folded into a single `panelary/_internal/` package and
  two private helpers moved next to the code that owns them. Nothing here was
  ever part of the documented public API, and every `pn.*` / `panelary.<public>`
  import is unchanged; the note exists so that older docs, plans and branches
  can be re-pointed:

  | Was | Is now |
  | --- | --- |
  | `panelary/_compat.py` | `panelary/_internal/_compat.py` |
  | `panelary/_numpy_stats.py` | `panelary/_internal/_numpy_stats.py` |
  | `panelary/_progress.py` | `panelary/_internal/_progress.py` |
  | `panelary/_utils.py` | `panelary/_internal/_utils.py` |
  | `panelary/_deps.py` | `panelary/_internal/_deps.py` |
  | `panelary/_ffd.py` | `panelary/_internal/_ffd.py` |
  | `panelary/_verbs.py` | `panelary/_internal/_verbs.py` |
  | `panelary/ranges.py` | `panelary/_internal/_ranges.py` |
  | `panelary/type_aliases.py` | `panelary/_internal/_type_aliases.py` |
  | `panelary/conversion.py` | `panelary/forecasting/_conversion.py` |

  The documented `require()` convention is therefore now
  `from panelary._internal._deps import require` (was `panelary._deps`), and
  `panelary._ffd.estimate_ffd_order` — announced under 0.5.0 — is reached as
  `panelary.econ.features.estimate_ffd_order`.

  **Five public modules became packages.** `feature_extractors` (3487 lines),
  `preprocessing` (1321), `catch22` (1066), `conformal` (663) and `plotting`
  (which absorbed the private `_plotting`) are now packages split into private
  submodules. `X.py` → `X/__init__.py` preserves the import path exactly, so
  every `from panelary.X import ...`, `pn.X.Y` and mkdocstrings `::: panelary.X`
  is unchanged — this is not a rename and needs no shim. The package root went
  from 24 loose modules to 9, all of them documented public API.

- Duplicated implementations collapsed onto single kernels, each proved
  equivalent before the merge: CAFE imputation (two implementations, two
  `_require_cafe`, one of which bypassed the `require()` convention with a bare
  `import cafe`) and cross-sectional neutralization (the `PanelTransformer` and
  the `.xs` expression namespace ran the same per-date `lstsq` with no shared
  code; verified bit-identical across 50 input/flag combinations first).

- `_ffd.py` reached up into `panelary.econ` through a deferred import — the sole
  cause of a latent import cycle. `estimate_ffd_order` moved to the module whose
  maths it already called; the leaf now has zero intra-package imports.

### Deprecated

- **`.panel.rs_vol`**: use `.panel.rolling_vol`, whose output is identical. It emits a
  `FutureWarning` once per process and will be removed no earlier than two minor
  releases from now. The name will never be reused for Rogers–Satchell; the real
  estimator is `econ.features.range_volatility(method="rogers_satchell")`.

### Removed

- `panelary/metrics/probabilistic.py`, a zero-byte module imported by nothing.
- `tests/test_changepoint_detection.py`, which imported nothing from `panelary`
  and asserted on the output of a CUSUM it defined inline.
- `conftest`'s `dunnhumby_retail` fixture: no test referenced it and it raised
  on load (`f64` → `i16` cast of NaN). Its only data file, `data/dunnhumby.parquet`
  (20 MB), is untracked as a result.
- A dead `FUNCTIME__TEST_MODE` branch in `conftest` calling `DataFrame.groupby`,
  removed in Polars 1.0 — it would have raised had the variable ever been set.
- **104 MB of unreferenced parquet** untracked from `data/` (the full-size `m5`
  train/test frames — only the `_sample` variants are ever loaded — plus
  `m4_1h_*` and `tourism`), and **22 MB of unreferenced images** from `docs/img`.
  Note this does not shrink the 235 MiB pack: untracking is not a history
  rewrite, and that decision has not been made.
- The docs site advertised a **third party's Discord** on every page, inherited
  verbatim from functime, with a second such link in the contributing guide.
  Both removed; the notebook-download block in the theme override is kept.
- The retired `PanelKit` alias `pk` survived in shipped docstrings and two test
  modules. Now `pn` throughout, per the stated convention.

## [0.5.0] — 2026-09-09 (source milestone)

The rename to **Panelary**, and the largest feature round so far: five design plans
implemented together. Four new capability pillars land (`detect`, `explain`,
`validation`, `econ`, plus factor extraction in `reduce`), a top-level verb API goes
in front of them, two long-standing numerical bugs are closed, and the light-core
gains from 0.4.0 are locked behind CI guardrails. No change to the mandatory
footprint: `[project.dependencies]` is still exactly `{numpy, polars}`.

### Changed — BREAKING: renamed to `panelary`

- **The import path and the PyPI distribution are both now `panelary`.**
  `import polars_features` and `pip install polars-features` no longer reach this
  project. The brand is Panelary; the canonical alias in the docs is
  `import panelary as pn`.
- **No compatibility shim ships, and none is planned.** A forwarding
  `polars_features` package would advertise a compatibility that has never been
  true. The last release on PyPI under the old name was `polars-features` 0.1.7 — a
  maintained fork of functime, with none of the panel API. 0.2.x, 0.3.x and 0.4.0
  were never published to PyPI under any name, so there is no released
  `polars_features` surface to forward to. See [MIGRATING.md](MIGRATING.md).
- **The public attribution hook is renamed `panelkit_shap_values` →
  `panelary_shap_values`.** This is the one rename that can break code you wrote:
  if you implemented that hook on a custom model so `explain.TreeAttributor` would
  pick it up, rename the method. It affects people tracking a git ref only — the
  hook never appeared in a PyPI release.
- **The test-guard environment overrides are renamed `PANELKIT_*` → `PANELARY_*`**:
  `PANELARY_IMPORT_BUDGET_MS`, `PANELARY_WHEEL_BUDGET_MB`, `PANELARY_DETECT_STRICT`.
- The repository, documentation site and package metadata all move to the
  `panelary` name.

### Added — a top-level verb API

- The capability pillars are now reachable as top-level verbs on the package:
  `pn.impute`, `pn.select`, `pn.features`, `pn.bubbles`, `pn.cluster`,
  `pn.regression`, `pn.causal` and `pn.reduce`. The underlying subpackages remain
  importable and unchanged; the verbs are a shorter front door, not a replacement.
  See the API reference for signatures.

### Added — `detect`: causal bubble, regime and changepoint detection

A fifth capability pillar. Every statistic is a function of data up to `t` and
nothing after it: recomputing a feature with more data appended returns the
**bitwise identical** value, asserted across fifteen expanding cut points and
every public entry point.

- **`bsadf_sequence` / `bsadf_panel`** — the backward sup-ADF (Phillips, Shi &
  Yu 2015). Built on a prefix-sum sufficient-statistic engine (`cumulative_moments`,
  `window_adf`): every one of the `~T²/2` nested windows costs `O(1)` to assemble,
  and `SSR = s − β̂'b` removes the residual pass entirely. `T = 1000` exhaustive
  (452,676 windows) in **~0.02 s of pure NumPy**, against 0.78 s for the fastest
  published C++ implementation, which is still `O(T³)` because it forms residuals
  in its inner loop. Agreement with per-window OLS: 1e-14.
- **`mc_table`** — one-pass nested critical values. On a driftless null the BSADF
  sequence is itself point-in-time, so paths nest and one simulation yields `cv[t]`
  for every `t`; draws are time-major so a wider table slices bitwise to a narrower
  one. Reproduces the published finite-sample 95% GSADF value at `T = 400`,
  `r0 = 0.10` as **2.2197**. A shipped fixed-point table serves the default call in
  0.4 ms, fingerprint-guarded against kernel drift.
  `kurozumi_boundary` and `training_max_cv` simulate nothing at all.
- **`focus`** — functional-pruning CUSUM: provably equivalent to running Page's
  CUSUM at every magnitude and every window length at once, no tuning parameter,
  `O(log n)` amortised. Exact against brute-force GLR (0.0), 100k points in 0.075 s.
- **`page_cusum`** in closed form (Lindley's recursion is a reflection, so it is two
  cumulative aggregations — `page_cusum_expr` gives the Polars expression),
  `shiryaev_roberts` in log space, `hb_cusum` with an analytic Chu–Stinchcombe–White
  boundary, `end_of_sample_S`, and one-sided `spot_variance` / `volatility_rescale`.
- **`breadth`, `residualise`, `panel_features`** — cross-sectional aggregation by
  participation rather than by mean, and backward-looking factor residualisation
  with betas frozen at `t`.

Deliberately refused: full-sample `GSADF` as a per-row feature, and episode peak /
end / duration. `min_window` is a required absolute integer — the conventional
`⌊T(0.01 + 1.8/√T)⌋` rule revises 41.2% of already-published cells when the sample
grows. No bootstrap critical values ship, because the standard wild bootstrap fits
its null on the whole sample.

### Added — `reduce`: leak-safe latent factor extraction

- `PCAFactors`, `HFAFactors`, `ICAFactors`, `RobustPCAFactors` plus the
  `pca_factors` / `hfa_factors` / `ica_factors` / `robust_pca_factors` functional
  cores. All emit `factor_1..r` columns from train-fit, sign-fixed loadings.
- **HFA** (higher-order multi-cumulant factor analysis), `order=3|4` — eigenanalysis
  of a cumulant matrix rather than the covariance matrix, recovering weak and
  Gaussian-masked non-Gaussian factors where PCA fails. Pure NumPy, with a blocked
  accumulation path (`block_rows=`) bounding peak memory at O(block·n) and a hard row
  guard. Clean-room from the published equations. `order=4` applies an Isserlis-derived
  Gaussian correction (`3·tr(S²)S² + 6·S⁴`) — without it the order-4 matrix is a
  polynomial in the covariance and merely re-finds the masking factor.
- Shared factor-count selectors `n_factors` / `bai_ng` (Bai–Ng IC_p1, IC_p2) /
  `eigenvalue_ratio` (Ahn–Horenstein). `n_factors=None` resolves on training rows only.

### Added — `explain`: leak-safe, panel-aware feature attribution

- `TimeAwareBackground` makes the SHAP reference set a fold-bound, past-only
  (`t' < t`, optional embargo), deterministically sampled, auditable object —
  closing the background-set leak that every other SHAP library leaves open.
- `TreeAttributor` (`PanelTransformer`, `panel_safe`/`leakage_safe`) dispatches to the
  models' own exact native TreeSHAP (XGBoost/LightGBM/CatBoost) and emits
  `shap_<feature>` columns keyed by `(entity, time)`, or a tidy long frame.
  `.check_efficiency()` verifies `E[f] + Σφ = f(x)` on the raw margin scale.
- Panel-native aggregation: `group_shap` (additive, exact) vs `joint_group_shap`
  (groups as coalition players), and `window_shap` on each entity's own calendar.
- `attribution_stability` / `background_sensitivity` / `attribution_drift` separate
  reference-induced oscillation from genuine regime drift.
- `interaction_values` / `interaction_matrix`: any-order Shapley interactions via
  `shapiq` interop (`max_order=k`).
- Custom models can supply their own exact attributions through the
  `panelary_shap_values` hook (renamed from `panelkit_shap_values`, see above).
- New optional extra `explain` (`shap`, `shapiq`). The `TreeAttributor` fast path
  needs neither.

### Added — `validation`: the honest validation & selection layer

- CPCV backtest-path reconstruction, purged walk-forward and conformal-calibration
  splits, Probabilistic/Deflated Sharpe, PBO, Romano-Wolf stepdown (FWER),
  Benjamini-Hochberg/Yekutieli (FDR), Diebold-Mariano (HAC + Harvey-Leybourne-Newbold),
  Hansen's SPA, the Model Confidence Set, CRPS/pinball/interval score/PIT, and
  moving-block/circular/stationary/wild/sieve bootstraps that never resample across a
  fold boundary. Pure NumPy + Polars — SPA and MCS are implemented natively rather than
  wrapped from `arch`, so the fold-boundary guarantee extends to them.
- `conformal`: time-series conformal prediction — ACI (Gibbs-Candès), Conformal-PID,
  NexCP and CQR, plus `conformal_calibration_split` so the calibration block is purged
  and embargoed. Coverage now holds under drift where naive split conformal collapses
  (0.89 vs 0.52 on a volatility ramp).

### Added — `econ`: panel & time-series econometrics

- **HDFE** — N-way fixed-effect absorption by alternating projections (Gaure/reghdfe)
  with classical, HC1, one-way and two-way (Cameron-Gelbach-Miller) clustered and
  Driscoll-Kraay standard errors; matches dense dummy-variable OLS to machine precision.
  `HDFETransformer` emits leak-controlled partialled-out features.
- **Heterogeneous panels** — Mean Group, Pesaran CCE-MG/CCEP and Pooled Mean Group,
  plus LLC / IPS / CIPS panel unit-root tests and the Pesaran CD test. Critical values
  are simulated from the estimator pipeline itself, not tabulated.
- **Fama-MacBeth** — per-date cross-sectional regression with Newey-West standard
  errors; winsorising and standardising are per-date, never global.
- **Diebold-Yilmaz connectedness** — generalised-FEVD spillover networks over a rolling
  VAR; total/directional/net connectedness as cross-entity features. Clean-room.
- **IVX** — predictive-regression inference that stays correctly sized under
  near-unit-root, endogenous predictors (5.6–7.1% empirical size at nominal 5%, vs
  8–27% for OLS); the IVX-Wald statistic doubles as a screening score (`IVXSelector`).
- **Double ML** — cross-fitted partially-linear DML over Panelary's purged and embargoed
  splitters, plus post-double-selection LASSO with the rigorous (plug-in) penalty.

### Added — `econ.features`: causal econometric feature generators

- Unit-root battery (ADF/KPSS/PP/DF-GLS/Ng-Perron/Zivot-Andrews with embedded
  critical-value tables), GPH & local-Whittle long-memory estimators, HAR-RV /
  bipower / jumps, Nelson-Siegel(-Svensson) curve factors, Amihud/Roll/Amivest
  liquidity, EVT Hill/POT-GPD VaR-ES, and a causal (trailing-window) seasonal-trend
  decomposition. A two-sided STL leaks and is deliberately not offered.
- `StationarityDifferencer`, `AutoFracDiff`, `HARModel`, `NelsonSiegel` and
  `CausalSeasonalDecomposer` — `PanelTransformer`s that learn on train and freeze.
- `panelary._ffd.estimate_ffd_order` — data-driven fractional-differencing
  order, wiring the long-memory estimators into the existing frac-diff filter.

### Added — the "interactions" theme

- `docs/concepts/interactions.md`: the shared functional-decomposition narrative tying
  `reduce`/HFA (higher-order structure in the *data*, `order=k`) to `explain`/Shapley
  interactions (higher-order structure in the *model*, `max_order=k`).

### Added — packaging guardrails

- Import-hygiene, dependency-drift and wheel-shape/size tests
  (`tests/test_import_hygiene.py`, `test_dependency_drift.py`,
  `test_wheel_guardrails.py`), plus a CI extras matrix that installs `[]`,
  `[recommended]` and `[all]` and runs the suite in each. Measured: 85 ms import,
  0.46 MB wheel. The budgets are overridable with `PANELARY_IMPORT_BUDGET_MS` and
  `PANELARY_WHEEL_BUDGET_MB`.
- `benchmarks/bench_hotspots.py` (ranked per-operation profile) and
  `benchmarks/show_capabilities.py` (optional-feature probe).
- `_numpy_stats.chebyshev_neighbour_counts`: exact, SciPy-free L-inf neighbour counts,
  so `sample_entropy` / `approximate_entropy` now work on the bare numpy+polars core
  (SciPy stays the faster backend when installed). Bare-core `test_tsfresh.py` went
  from 8 failed / 221 passed to 229 passed.

### Changed

- catch22 is 1.2×–2.0× faster (bit-exact): the remaining Python scans in
  `FC_LocalSimple_*`, `SB_MotifThree`, `SB_TransitionMatrix`, `_longest_run`,
  `CO_FirstMin_ac`, `CO_f1ecac`, `PD_PeriodicityWang` and `DN_OutlierInclude_*`
  are vectorised.
- k-Shape clustering is 4×–9× faster to fit and 8×–14× faster to score (bit-exact):
  forward FFTs are computed once per series/centroid instead of once per pair.
- `reduce.CrossSectionalPCA.transform` is 1.3×–2.0× faster (one array conversion
  instead of one per date).
- The test suite runs with `-n auto --dist loadfile` in CI and `make test`:
  **15+ minutes serial → 67 seconds** on 8 cores (1585 passed, 8 pre-existing
  failures in `tests/test_cusum_pure.py`). Those 8 were resolved later in the
  same cycle: their Rust-parity baselines had been captured from the extension
  removed in 0.4.0 and cannot be regenerated, so they now skip with that reason
  rather than fail. The file stands at 4 passed, 6 skipped.
- The mypy job no longer pretends. It reported ~1040 errors while configured as
  a hard gate, so it had never passed; it now ratchets against a baseline and
  fails only when the count rises.
- Every CI job has a `timeout-minutes`.
- `make check` runs lint, type-check and tests as one command.
- CI/release workflows dropped the dead Rust/maturin steps; releases now build a
  single universal `py3-none-any` wheel.
- Documentation is published by CI. GitHub Pages had never been enabled and the
  declared `site_url` returned 404; `docs/CNAME` pointed at `docs.functime.ai`,
  a domain this project does not control.

### Fixed

- **`pn.detect` raised `AttributeError`.** `detect` — 0.4.0's headline feature,
  37 public symbols — was never added to the package `__init__.py`. Nine
  modules were unreachable in total (`detect`, `forecasting`, `llm`, `metrics`,
  `backtesting`, `conformal`, `cross_validation`, `evaluation`, `plotting`);
  seven more resolved only by import side-effect and were absent from
  `__all__`. All are now reachable, and `tests/test_public_api.py` fails the
  build if a public subpackage is ever left unwired again.
- **`panelary.backtesting` could not be imported by any path.** A cycle
  (`backtesting` → `forecasting._reduction` → `forecasting/__init__` →
  `elite` → `backtesting`) meant every import of it raised `ImportError`.
  `forecasting/elite.py` now imports `backtest` inside the function that uses
  it, matching the pattern `base/forecaster.py` already used.
- **Broken `pip install` hints.** `forecasting/__init__` advertised the extras
  `lgb`, `cat` and `xgb`; none exist (the real names are `lightgbm`,
  `catboost`, `xgboost`), so following the hint produced "no matches found".
  Those names were also bound to an `ImportError` *instance*, making
  `fc.lightgbm` a value rather than something that raised, so failures
  surfaced later as a confusing "not callable" `TypeError`.
- **`import panelary.llm` required an API key.** The OpenAI client was
  constructed at module scope and raised `ValueError` when `OPENAI_API_KEY`
  was unset. It is now built on first use, and the module's imports route
  through `_deps.require` like every other optional dependency (its old hint,
  `polars_features[llm]`, was not a pasteable distribution name — under the new
  name the import name and the distribution name coincide, so the whole class of
  mistake is gone).
- `panelary/forecasting/elite.py` no longer imports scikit-learn at
  module scope, which was defeating the light-core guarantee that the extras
  matrix exists to defend.
- **frac-diff divergence** (one of two known numerical bugs): `ffd_weights` now rejects
  `d < 0`, whose binomial weights are not summable and made the truncated fixed-width
  filter diverge — at `d=-0.5` it ran to the 100 000-term safety cap and nulled every
  row of a normal-length series. Two further defects found in the same function:
  `max_width` was checked *after* appending (so `max_width=1` returned two weights),
  and a legal `d` with an unreachable `threshold` silently returned a 100 000-tap
  kernel instead of raising. Regression tests carry hand-computed golden weights.
- **Deflated Sharpe `N`/`V`** (the second known bug): the formula itself was verified
  correct against Bailey & López de Prado (2014) and pinned with independently computed
  golden values. The real defect was the `(N, V)` *pairing* in `_reconstruct_paths`,
  which combined the user's trial count `N` with the variance of one strategy's CPCV
  path Sharpes as a proxy for `V`. `cross_validate` / `validate.cpcv` now accept
  `trial_sharpes=`, deriving both from the same sample.
- **catch22 is now SciPy-independent.** `catch22.PD_PeriodicityWang_th0_01` returned
  *different values* depending on whether SciPy was installed: its
  `LSQUnivariateSpline` detrend degraded silently to a zero spline on the bare core
  (140.0 → 0.0 on a 512-point random walk). The least-squares cubic spline is now
  fitted in pure NumPy (`catch22._lsq_spline_fit`, a Cox-de Boor B-spline design
  matrix + `lstsq`), matching SciPy to ~1e-14 over n = 8..2048 and reproducing every
  SciPy-captured golden value exactly. All 24 features now compute on numpy + polars
  alone.
- **The README quickstart documented a library that was never shipped.** None of
  `pk.col(...)`, `pk.transform.winsorize`, `pk.models.lgbm_classifier` or
  `pk.model_selection.validate.cpcv` exists, and the sample used a
  `.panel.pct_change` method that does not exist and passed
  `triple_barrier(max_holding="10d")` where the real parameter is an integer.
  The quickstart has been replaced with one that was actually executed against
  the package.
- **The canonical alias is now `pn`.** `import panelary as pn` is used
  consistently across the README, every documentation page, `llms.txt`,
  `AGENTS.md` and the site. The old `pk` alias was short for the pre-launch
  codename and is retired.
- **README badges advertised Python 3.8+**; `pyproject.toml` requires `>=3.10`.
  The badges now match the metadata.
- **`CONTRIBUTING.md` described a project that no longer exists** — "Rust +
  Polars under the hood", with a `src/` directory of Rust kernels to contribute
  to. There is no `src/`, and the package has been pure Python since 0.4.0.

### Removed

- The `signatures` extra (documented RESERVED/UNUSED; its only reference
  anywhere was the `_deps` mapping), the `rust` keyword and the `maturin` dev
  dependency (no Rust extension since 0.4.0), the dead `[tool.hypothesis]`
  block (Hypothesis does not read `pyproject.toml`, so `deadline = 0` had no
  effect), a tracked 4.5 MB pre-0.4.0 Windows wheel, and `functime_rename.py`
  (a one-shot fork-migration script that rewrote every `.py` in the repo).
- The dangling `narwhals` → `interop` row in `_deps._MODULE_TO_EXTRA` (the `interop`
  extra went away in 0.4.0) and the corresponding docs entry.
- **Third-party analytics on the documentation site.** The site was reporting to a
  Google Analytics property (`G-CYGTL9FJ4R`) that belongs to the upstream functime
  docs and was inherited wholesale in the original import commit — it was never
  ours, and readers were being measured by someone else. Analytics is now disabled.

### Deferred

Every milestone that assumed a compiled extension was dropped, since 0.4.0 ships a
pure-Python wheel: the native Arrow/Polars TreeSHAP kernel and the sparse
Möbius/Fourier (SPEX) engine (`explain` M6/M7), the Rust HFA cumulant contraction
(`reduce` M6), vendoring the `tsecon` crates and its golden-fixture CI harness
(econometrics M7), and `augurs`-backed MSTL. DCC-GARCH, vine copulas and Bayesian
VAR/FAVAR remain out of scope by design.

---

> **Everything below this line predates the rename.** These entries were written
> while the package was published as `polars-features` and imported as
> `polars_features`, and those names are left exactly as they were — they record
> what existed at the time and are not instructions to follow today. (The *brand*
> in the prose has been normalised to Panelary; the project's working name changed
> more than once before launch, and reviving the dead codenames would help nobody.)
> For anything you actually run, use `panelary` and read [MIGRATING.md](MIGRATING.md).

---

## [0.4.0] — 2026-09-04

*Never published to PyPI.* A "light package" release: a numpy + polars core,
~10× faster import, and a pure-Python distribution (the Rust extension is gone).
Two **breaking** structural changes are called out below.

### Changed — BREAKING: slim hard dependencies

- **`pip install polars-features` now installs only `numpy` + `polars`.**
  `scikit-learn`, `scipy`, `flaml`, `holidays`, and `tqdm` moved out of the hard
  dependencies into optional extras (`ml`, `scipy`, `forecasting`, `seasonality`,
  `progress`). Feature code imports them lazily via `polars_features._deps.require`,
  which raises a single actionable `pip install 'polars-features[<extra>]'` message
  when one is missing. **To restore the previous batteries-included behavior:**
  `pip install 'polars-features[recommended]'` (ml + scipy + seasonality + cafe) or
  `[all]`.

### Changed — BREAKING: pure-Python distribution (Rust extension removed)

- **The compiled Rust extension (`src/`, Cargo, maturin) has been removed.** Panelary
  now ships as a single universal `py3-none-any` wheel — no compiler, no per-platform
  wheels, trivial installs everywhere. An audit found the crate was net-negative: its
  fractional-differencing kernel was already dead, its least-squares kernel was 35–500×
  *slower* than numpy, and Lempel–Ziv showed no gain. The only real win was CUSUM, now
  reimplemented in pure Python with an optional `numba` fast-path via the new `fast`
  extra (`pip install 'polars-features[fast]'`). Build backend switched maturin → hatchling.

### Changed — packaging & lighter import

- **Lighter `import polars_features`.** `scipy`, `scikit-learn`, and `cloudpickle`
  are no longer imported at `import polars_features` time; heavy back-ends are now
  loaded lazily at first use via `polars_features._deps.require(...)`, which raises a
  single actionable `pip install 'polars-features[<extra>]'` hint when a dependency
  is missing.
- **Dropped `cloudpickle`** from the hard dependencies — the only use (persisting a
  fitted sklearn regressor in the deseasonalize/reseasonalize path) is now handled by
  the stdlib `pickle` module. No functional change; the serialized objects are
  top-level library classes that `pickle` round-trips identically.

### Added — optional extras

- New named extras so users and tools can already target slim installs and so the
  `require(...)` install hints resolve to real extras:
  `ml` (`scikit-learn`), `scipy`, `progress` (`tqdm`), `seasonality` (`holidays`),
  `forecasting` (`flaml` + `tqdm`), `automl` (`flaml[automl]` + `lightgbm`),
  `lightgbm`, `catboost`, `xgboost`, and `ann` (`pylance`, for the `forecasting.lance`
  ANN reduction).
- The booster / ANN extras (`lightgbm`, `catboost`, `xgboost`, `ann`) previously did
  not exist even though `forecasting` error messages pointed at them — this makes
  `pip install 'polars-features[lightgbm]'` (etc.) actually work.
- `recommended` extra — a batteries-included bundle (`ml` + `scipy` + `seasonality`
  + `cafe`) that reproduces the old effective feature set for users who want
  `pip install` to "just work".
- Refreshed the `all` extra to union every real optional feature set.

### Removed

- Dead `interop` extra (`narwhals`) — `narwhals` is not imported anywhere in the
  package (it is only duck-typed in comments).

### Notes

- The `signatures` extra (`iisignature`) is retained but **reserved/unused** — no
  code imports `iisignature` yet and its license must be verified before it is
  advertised. (Removed outright in 0.5.0.)

## [0.3.0] — 2026-09-04

*Never published to PyPI.* Unsupervised toolkit (clustering, dimensionality
reduction, unsupervised feature selection) ported leak-safely from the Sov.ai SDK,
plus a cross-sectional/factor evaluation layer and four confirmed correctness fixes.
Every learned method fits on the training fold only; genuinely offline methods are
gated behind `leakage_safe=False`.

### Added — clustering (`polars_features.cluster`)

- `KShapeClusterer` — leak-safe k-Shape time-series clustering (FFT normalized
  cross-correlation + Shape-Based Distance), centroids learned on train and frozen;
  emits per-`(entity, time)` distance columns + a hard label; static / expanding /
  fixed-window modes. Pure-NumPy engine, no torch.
- `CrossSectionalClusterer` — clusters entities by their same-date feature vectors
  (KMeans / agglomerative), scaler fit on train only.
- Public utilities `sbd`, `ncc`, `k_from_n_entities`.

### Added — dimensionality reduction (`polars_features.reduce`)

- `PanelPCA` and `PanelSVD` / `PanelFactorAnalysis` / `PanelRandomProjection` /
  `PanelKernelPCA` / `PanelNMF` — leak-safe reducers (scaler + rotation + auto
  `n_components` fit on train only, deterministic component sign-fixing).
- `StatisticalFactors` — K statistical factors from a returns panel (train-fit
  loadings); `scope="global"` is gated `leakage_safe=False`.
- `CrossSectionalPCA` — per-date cross-sectional reduction.
- Optional `PanelUMAP` via the new `dimreduce` extra (`umap-learn`).

### Added — unsupervised feature selection (`polars_features.select`)

- `pfa` / `PFASelector` — Principal Feature Analysis (PCA loadings clustered, one
  representative feature per cluster; unsupervised, complements `mrmr`).
- `variance`, `correlation`, `select_top`, `projection_importance`, and
  `VarianceSelector` / `CorrelationSelector` transformers.

### Added — cross-sectional / factor evaluation (`polars_features.factor`)

- `forward_return` — the single audited, leak-safe forward-return aligner
  (backward per-entity shift with a gap guard).
- `ic` / `ic_summary` — per-date information coefficient (rank / Pearson), ICIR, t-stat.
- `portfolio_sort` — per-date quantile buckets, long-short spread, monotonicity.
- `orthogonalize` — per-date feature-set de-correlation (Gram-Schmidt / QR).
- `.xs.standardize` and `.xs.rank(normalize="unit"|"centered"|"uniform")`.

### Fixed

- **Deflated Sharpe Ratio**: `cross_validate` / `validate.cpcv` no longer deflate
  against `n_paths` (CV geometry) with a fallback variance — they now take an explicit
  `n_trials` (warning + `n_paths` floor when omitted) and use the empirical
  cross-trial variance `V = var(path_sharpes, ddof=1)`. New NaN-safe, annualization-aware
  `_sharpe`; PBO can rank by Sharpe (`statistic="sharpe"`). (Superseded by the
  `trial_sharpes=` fix in 0.5.0.)
- **`select.mda`**: permutation is now within-entity by default
  (`permute_within="entity"`) instead of a global cross-entity/time shuffle that
  produced off-manifold rows and inflated importances.
- **Fractional differencing**: consolidated to a single `ffd_weights` / `frac_diff_expr`
  source of truth (`polars_features._ffd`); all five Python surfaces now agree bit-for-bit
  (parity-tested), removing the Rust `threshold=0.0` divergence from the Python path.
- **`preprocessing.impute`**: `bfill` / `interpolate` now emit a `LeakageWarning`
  (opt out with `allow_leaky=True`); steers users to the point-in-time CAFE path.

## [0.2.0] — 2026-09-02

*Never published to PyPI.* First cut of the Panelary panel core, plus the leak-safe
feature-engineering, labeling, and validation layer landing on top of the
functime-derived engine.

### Added — panel core (shipped in-repo, experimental)

- `PanelFrame` — typed, lazy view over a long-format `(entity, time, *features)` panel.
- Leak-safe `Pipeline` with sklearn ergonomics and `panel_safe` / `leakage_safe` contracts
  (`PanelTransformer` / `PanelEstimator`).
- `.panel` (per-entity, causal) and `.xs` (cross-sectional) Polars expression **and**
  frame-level namespaces, registered as an import side effect.
- Finance-grade, leak-safe cross-validation: `PurgedKFold` and `CombinatorialPurgedCV`
  (CPCV), plus panel-aware `expanding_window_split` / `sliding_window_split`
  (López de Prado, *Advances in Financial Machine Learning*).
- Backtest-overfitting metrics: `deflated_sharpe_ratio` and
  `probability_of_backtest_overfitting` (PBO via CSCV).

### Added — landing this release

- CAFE imputation: `cafe_impute` (`polars_features.preprocessing`) and `CafeImputer`
  (`polars_features.imputation`), powered by the optional `cafe-impute` dependency
  (MIT, Sov.ai) via the new `cafe` extra.
- Bulk `extract_features` (`polars_features.feature_extractors`).
- Cross-sectional `.xs` operations.
- Triple-barrier labeling: `triple_barrier` (`polars_features.label`).
- catch22 feature set (`polars_features.catch22`) — clean-room from Lubba et al. 2019.
- Leakage verifier `assert_no_lookahead` (`polars_features.testing`).
- CPCV runner: `cross_validate` / `validate` / `CVReport`
  (`polars_features.core.model_selection`).

### Changed

- Bumped version to `0.2.0` (past the live PyPI `polars-features` 0.1.7); aligned
  `Cargo.toml`.
- Fixed `__version__` (was functime's `0.9.5`) and the package docstring to describe
  the project.
- Top-level exports now use narrow `try/except ImportError` with a `warnings.warn`
  instead of blanket `contextlib.suppress(Exception)` (which silently hid real import bugs).
- Repositioned the project story: functime is **actively maintained**; Panelary interoperates
  with functime/Nixtla rather than replacing them. Corrected `README.md`, `CHANGELOG.md`,
  `NOTICE`, and docs.
- Packaging hygiene: removed the committed prebuilt wheel from git and ignore `*.whl`;
  fixed the stale `Makefile` (uninstall `polars_features`, `BASE ?= main`, `[dev]` extra);
  fixed user-facing `pip install functime[...]` strings to `polars_features[...]`.
- Documentation: mkdocstrings API pages now target `polars_features.*`; `mkdocs.yml`
  site/repo URLs point at the project's own locations.

## [0.1.x] — the "maintained functime" wedge

The 0.1 line is the only one that ever reached PyPI, and it did so under the name
**`polars-features`**: 0.1.0, 0.1.5, 0.1.6 and 0.1.7. It was a drop-in, *maintained*
functime with modern packaging — none of the panel API described above existed in it.
**0.1.7 is the last release under the old name**; there is no 0.1.8, and no
`polars_features` release will ever contain the current API.

### Added

- Verified compatibility with current Polars (`polars>=1.29`).
- Published wheels for Linux/macOS/Windows on supported Python versions.
- Green CI, test suite passing, reproducible builds.
- A rebranded documentation site retaining the functime API surface.
- A migration note for functime users (same APIs, new home).

### Notes

- Out of scope for the 0.1 line, and delivered later: `PanelFrame` / leak-safe
  `Pipeline` / CPCV / labeling and the full panel module taxonomy (0.2.0), the
  clean-room catch22 feature set (0.2.0), and the public package rename (0.5.0).

## [Phase 0] — modernization & foundation

Pre-0.1 groundwork, recorded for completeness.

### Added

- `NOTICE` file crediting functime as the upstream this work is derived from, with
  Apache-2.0 third-party notices and a clean-room statement for catch22 (reimplemented
  from Lubba et al. 2019, not vendored from GPL `pycatch22`).
- `llms.txt` discovery file (per the llms.txt convention) summarizing the project, its
  module taxonomy, and core concepts for coding agents.
- `CHANGELOG.md` (this file).
- Own-branded documentation: `docs/quickstart.md` and `docs/leakage.md`
  (correctness-by-construction narrative).

### Changed

- Repositioned the project as a named product — "leak-safe, Rust-fast feature engineering
  and ML for panel data, built on Polars" — across `README.md`, `mkdocs.yml`, and docs.
  (The "Rust-fast" claim stopped being true in 0.4.0, which removed the extension.)
- Rewrote `README.md` with the product one-liner/tagline, prominent functime credit,
  install guidance (note: import name remains `polars_features`), a 60-second quickstart
  of the target panel API, an honest shipped-vs-roadmap table, and ecosystem positioning.
- Updated `mkdocs.yml` site name/description and navigation.
- Updated `CONTRIBUTING.md` to describe the Tier B/C (Python-first, low Rust barrier)
  contribution path, the `panel_safe`/`leakage_safe` contracts, and good-first-issue posture.

### Notes

- Infrastructure in progress at the time: modern packaging via `pyproject.toml`
  (maturin + abi3 wheels), CI and multi-platform wheel builds, and core panel protocol
  scaffolding (`PanelFrame`, leak-safe `Pipeline` contracts) in design phase.
- No public Python or Rust APIs were renamed in Phase 0; the package rename was
  deferred. It finally landed in 0.5.0, as `panelary`.
- The functime-derived engine (feature extractors, forecasting, preprocessing, seasonality,
  cross-validation, metrics, LLM analysis) was unchanged and remained importable from
  `polars_features`.
