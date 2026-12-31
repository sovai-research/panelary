<div align="center">

# NoGPU

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/sovai-research/nogpu/blob/HEAD/LICENSE)
[![Polars](https://img.shields.io/badge/built%20on-Polars-CD792C.svg)](https://pola.rs/)
[![Docs](https://img.shields.io/badge/docs-sovai--research.github.io-informational.svg)](https://sovai-research.github.io/nogpu/)

[Documentation](https://sovai-research.github.io/nogpu/) ·
[Quickstart](https://sovai-research.github.io/nogpu/quickstart/) ·
[Leakage & correctness](https://sovai-research.github.io/nogpu/leakage/) ·
[Contributing](https://github.com/sovai-research/nogpu/blob/HEAD/CONTRIBUTING.md)

</div>

**CPU models for series, tables and panels.**

NoGPU has one goal for each task. Find the strongest model that works on a
CPU, build a better one where the available choices fall short, and publish
the comparison, including the losses. The [benchmarks](https://nogpu.ai)
show the evidence. The [playground](https://nogpu.ai/embed/all) lets you
break a signal and try to repair it in your browser.

```bash
pip install nogpu
```

```python
from nogpu import ng

sales = [30, 32, 34, 33, 42, 15, 11] * 20
print(ng.inspect(sales)["kind"])
forecast = ng.forecast(sales, horizon=7, season=7)
print(forecast)
```

One row per step gives the mean and the lower and upper bounds. With just
one series, ranges can be too narrow or too wide. Compare coverage and
width on later observations. The [CPU options](https://sovai-research.github.io/nogpu/cpu-options/)
include calibration from released errors, past-only gap filling, versioned
event summaries, frozen lag models and text features.

## Automatic or pinned

`ng.forecast` uses the default in the installed release. `ng.forecast_a`
keeps the first generation. The same choice is available for every model.
Try [adaptive selection](https://sovai-research.github.io/nogpu/selection/)
for forecasting, imputation or prediction. The default stays fixed until
a policy improves on independent comparisons including selection cost.

```python
from nogpu import ng

data = [2, 10, 5, 7] * 18 + list(range(60))
profile = ng.profile(data, task="forecast", as_of=71)
out, plan = ng.run(data, task="forecast", as_of=71, horizon=3, policy="adaptive")
print(profile["profile"]["value"]["period"])  # 4
print(plan["selection"]["selected"])           # seasonal
```

`as_of=71` includes the first 72 observations. Later data cannot
inform this decision. Use `available_at` for reports with a publication
delay and `known_at` for the release of supervised labels.

| Automatic | Pin Generation A | CPU model |
| --- | --- | --- |
| `ng.forecast()` | `ng.forecast_a()` | PyraForecast |
| `ng.impute()` | `ng.impute_a()` | PyraImpute |
| `ng.cluster()` | `ng.cluster_a()` | PyraCluster |
| `ng.detect()` | `ng.detect_a()` | PyraDetect |
| `ng.predict()` | `ng.predict_a()` | PyraBoost |
| `ng.reduce()` | `ng.reduce_a()` | PyraMap |
| `ng.select()` | `ng.select_a()` | PyraSelect |
| `ng.change()` | `ng.change_a()` | PyraChange |
| `ng.monitor()` | `ng.monitor_a()` | PyraMonitor |

**Python 3.10 or newer.** The base install includes NumPy and Polars.
Install `pip install "nogpu[pyra]"` for clustering and maps, or
`pip install "nogpu[pyraboost]"` for prediction with CatBoost and pandas.
For [two-day shop forecasts](https://sovai-research.github.io/nogpu/user-guide/pyra/boost/#two-day-forecasts-with-prices-or-promotions),
`ng.predict` can combine recent orders with a pair of prices or promotion flags
known at the cutoff. Choose `stabilize="drivers"` or use `"drivers_only"` to skip the trees.
Automatic and pinned calls use the same dependencies. Calls run locally.

[Choose between three approaches per task](https://sovai-research.github.io/nogpu/user-guide/pyra/choosing/)
· [Inputs, cutoffs and plans](https://sovai-research.github.io/nogpu/automatic/)
· [Moving from Panelary](https://github.com/sovai-research/nogpu/blob/main/MIGRATING.md)

## Working directly with the panel API

The lower-level API uses `import nogpu as pn`. Choose it when you need
explicit panel transformations, a fitted estimator or the Pyra classes.

```python
import numpy as np
import polars as pl
import nogpu as pn

hour = np.arange(500)
day = np.sin(2 * np.pi * hour / 24)
noise = np.random.default_rng(0).normal(scale=0.1, size=(2, 500))
df = pl.DataFrame({
    "sensor": "roof",
    "hour": hour,
    "inside": 20 + day + noise[0],
    "outside": 12 + 4 * day + noise[1],
}).with_columns(
    pl.when(pl.col("hour") % 60 > 5).then("inside").alias("inside")  # six hours missing
)

filled = pn.pyra.impute(df, entity="sensor", time="hour")
```

| Job | Function |
| --- | --- |
| Fill gaps, from the past only | [`pn.pyra.impute`](https://sovai-research.github.io/nogpu/user-guide/pyra/impute/) |
| Group similar things | [`pn.pyra.cluster`](https://sovai-research.github.io/nogpu/user-guide/pyra/cluster/) |
| Map complex data | [`pn.pyra.map`](https://sovai-research.github.io/nogpu/user-guide/pyra/map/) |
| Forecast many series | [`pn.pyra.forecast`](https://sovai-research.github.io/nogpu/user-guide/pyra/forecast/) |
| Spot odd readings in a finished recording | [`pn.pyra.detect`](https://sovai-research.github.io/nogpu/user-guide/pyra/detect/) |
| Watch a live stream | [`pn.pyra.monitor`](https://sovai-research.github.io/nogpu/user-guide/pyra/monitor/) |
| Find where a finished recording changed | [`pn.pyra.change`](https://sovai-research.github.io/nogpu/user-guide/pyra/change/) |
| Choose useful columns | [`pn.pyra.select`](https://sovai-research.github.io/nogpu/user-guide/pyra/select/) |
| Predict from a table or a panel | [`pn.pyra.PyraBoost`](https://sovai-research.github.io/nogpu/user-guide/pyra/boost/) |

[![Drawing from nogpu.ai: for each task, how much cheaper and how much better or worse the best CPU method is than the best GPU method](https://nogpu.ai/cards/every-task.png)](https://nogpu.ai/#every-task)

The drawing comes from [nogpu.ai](https://nogpu.ai/#every-task). The runs behind it are previews
from one laptop, and GPU bills that were estimated rather than run are marked.

[NoGPU](https://nogpu.ai), which we also run, measures them beside the best published CPU and
GPU methods and shows where they lose. PyraBoost has no published result yet. The
[guide](https://sovai-research.github.io/nogpu/user-guide/pyra/) says which of them see
the future, and when not to use each one.

To see what your own run cost, put it inside a
[receipt](https://sovai-research.github.io/nogpu/user-guide/receipt/):

```python
with pn.receipt():
    filled = pn.pyra.impute(df, entity="sensor", time="hour")
```

It prints the processor time, the price of that time, and how quickly an A100 would have to
finish to cost the same. Nothing is sent anywhere.

## Replay a decision

Two stores need help packing Monday's orders. Each evening the store with the larger
reported order count gets an extra shift. Both stores correct their counts later.
This synthetic example runs with just the core install.

```python
import nogpu as pn
import polars as pl

decisions = pl.DataFrame({"store": ["North", "South"] * 3, "day": [1, 1, 2, 2, 3, 3]})
reports = pl.DataFrame({
    "store": ["North", "South", "North", "South"],
    "event_time": [1, 1, 1, 1],      # All counts refer to Monday.
    "knowledge_time": [1, 1, 2, 3],  # The corrections arrive Tuesday and Wednesday.
    "orders": [80, 95, 110, 118],
})

def replay(rows):
    known = pn.asof_join(decisions, rows, entity="store", time="day", values="orders")
    return known.sort("orders", descending=True).group_by("day").first().sort("day")

choices = replay(reports)
print(choices["store"].to_list())  # ['South', 'North', 'South']

# Remove Wednesday's correction. Monday and Tuesday must be unchanged.
earlier = replay(reports.filter(pl.col("knowledge_time") <= 2))
assert earlier.head(2).equals(choices.head(2))
```

On Tuesday North led by 110 orders to 95. Using Wednesday's corrected 118 for
South would send the shift to the wrong store in Tuesday's replay. Supply real
release dates to reproduce this check on your data. A table that keeps only the
last revision cannot tell you what was known earlier.

## Optional extras

The core uses only `numpy` and `polars`. Install extras for the features you need.

```bash
pip install "nogpu[recommended]"   # batteries included: ml, scipy, seasonality, cafe
pip install "nogpu[cafe,explain]"  # pick exactly what you need
pip install "nogpu[all]"           # everything, a large download
```

| Extra | Unlocks |
| --- | --- |
| `ml` | scikit-learn-backed estimators, selection, reduction, clustering |
| `scipy` | scientific kernels used by feature extraction, catch22, metrics |
| `seasonality` | holiday/calendar effects (Fourier terms need nothing) |
| `pyra`, `pyraboost` | the [Pyra models](#fast-models-no-gpu): SciPy, and CatBoost for `PyraBoost` |
| `cafe` | CAFE point-in-time imputation (`CafeImputer` / `cafe_impute`) |
| `explain` | SHAP / Shapley-interaction feature attribution |
| `dimreduce` | UMAP non-linear dimensionality reduction |
| `lightgbm`, `xgboost`, `catboost` | gradient-boosting back-ends |
| `forecasting`, `automl` | the functime-derived forecasting and AutoML paths |
| `schema`, `fuzzy` | declarative schemas for `pn.quality`, faster fuzzy matching for `pn.clean` |
| `llm` | LLM-assisted panel analysis |
| `viz` | Plotly plotting helpers |
| `gpu` | the Polars GPU engine (`.collect(engine="gpu")`), Linux with CUDA 12 |
| `ann`, `fast`, `progress` | approximate nearest neighbours, numba JIT, progress bars |
| `recommended` | the usual choice: `ml`, `scipy`, `seasonality` and `cafe` |
| `all` | every feature extra (`gpu` on Linux only) |

Development and documentation toolchains are `dev` and `docs`; see [`CONTRIBUTING.md`](https://github.com/sovai-research/nogpu/blob/HEAD/CONTRIBUTING.md).

## The golden path

Each stage of the workflow has one obvious entry point on the top-level `pn` namespace, so you rarely have to remember which submodule a method lives in. Drop to the underlying classes when you want the full parameter surface.

| Stage | Verb | What it covers |
| --- | --- | --- |
| Fill gaps | `pn.impute` | Point-in-time imputation: CAFE, PyraImpute and simpler baselines |
| Engineer | `pn.features` | Bulk and per-column leak-safe feature generation |
| Narrow | `pn.select` | Feature selection under purged cross-validation |
| Compress | `pn.reduce` | Latent factors and dimensionality reduction |
| Group | `pn.cluster` | Time-series and cross-sectional clustering |
| Fit | `pn.regression` | Panel regression and panel-aware ML estimators |
| Explain | `pn.causal` | Causal and econometric panel estimators |
| Detect | `pn.bubbles` | Explosive-behaviour and change-point detection |

Full signatures live in the [documentation](https://sovai-research.github.io/nogpu/).

The [Quickstart](https://sovai-research.github.io/nogpu/quickstart/) builds a synthetic price panel and walks through
feature extraction, labels, imputation and purged cross-validation.

## What's inside

| Area | Module |
| --- | --- |
| `PanelFrame`, leak-safe `Pipeline`, `PanelTransformer` / `PanelEstimator` protocols | `pn.core` |
| `.panel` / `.xs` expression and frame namespaces (typed `.pyi` stubs ship in the wheel) | `nogpu.namespaces` |
| Panel-native preprocessing: scaling, ranking, neutralization, `frac_diff` | `pn.transform` |
| Point-in-time imputation (CAFE and baselines) | `pn.imputation` |
| Triple-barrier and related leak-safe labeling | `pn.label` |
| Feature selection: MRMR, PFA, correlation, variance, MDI/MDA | `pn.select` |
| Dimensionality reduction: PCA, ICA, hierarchical and robust factors | `pn.reduce` |
| Panel clustering, including k-Shape and cross-sectional | `pn.cluster` |
| Cross-sectional factor evaluation: ICs, neutralization, portfolios | `pn.factor` |
| Econometrics: HDFE, Fama–MacBeth, IVX, DML, connectedness, EVT, HAR-RV | `pn.econ` |
| Leak-safe, panel-aware SHAP attribution | `pn.explain` |
| Explosive-regime, bubble and change-point detection (GSADF/BSADF, CUSUM/FOCuS) | `pn.detect` |
| Purged and combinatorial-purged CV, deflated Sharpe, PBO | `pn.core`, `pn.validation` |
| Label concurrency, sample weights, event sampling, bet sizing | `pn.weights`, `pn.sample`, `pn.sizing` |
| As-of covariance and market state | `pn.covariance` |
| Nonlinear dependence and feature screening | `pn.depend` |
| Shape algebra and trailing-window embeddings | `pn.shape`, `pn.embed` |
| Evolutionary search for causal formulas | `pn.evolve` |
| Data checks, point-in-time cleaning, synthetic panels | `pn.quality`, `pn.clean`, `pn.synth` |
| 100+ Polars-native feature extractors (`ts` namespace), catch22, `extract_features` | `pn.feature_extractors`, `pn.catch22` |
| Forecasting (linear, kNN, GBM, conformal, censored, AutoML) | `pn.forecasting`, `pn.models` |
| Metrics, evaluation, backtesting, seasonality, LLM analysis | `pn.metrics`, `pn.evaluation`, `pn.backtesting`, `pn.seasonality`, `pn.llm` |
| Point-in-time compilation (`causalize`) and borrowed accuracy | `pn.leakage` |
| The leakage verifier and test helpers | `pn.assert_no_lookahead`, `pn.testing` |

Every operator also registers a machine-readable `FeatureSpec` in `pn.registry` carrying its safety contract, provenance and license (79 registered by `import nogpu`: `ts`=47, `xs`=11, `econ`=8, `factor`=4, `panel`=4, `label`=3, `sample`=2; 149 once the lazy `covariance` (8), `evolve` (52) and `shape` (10) packages load).

See [`CHANGELOG.md`](https://github.com/sovai-research/nogpu/blob/HEAD/CHANGELOG.md) for release history and [the roadmap](https://sovai-research.github.io/nogpu/roadmap/) for what is next.

## How NoGPU fits in the ecosystem

NoGPU is opinionated about **panel-native correctness and ML workflow**, and deliberately *depends on* the ecosystem rather than competing with it:

- **`functime`** — NoGPU is built on functime's Polars-native feature-extraction and forecasting engine (Apache-2.0), which we reuse and credit. We add the panel object, leakage safety, labeling, and validation on top; we interoperate with functime, we don't replace it.
- **`polars-ds` / `polars_ta`** — we build on and recommend these for general Polars-native data-science and technical-analysis primitives. NoGPU focuses on the panel object, leakage safety, labeling and validation that sit *above* them.
- **Nixtla (`statsforecast`, `mlforecast`, …)** — Nixtla owns forecasting. NoGPU's centre of gravity is leak-safe feature engineering, labeling, selection, attribution and cross-sectional ML for panels. We interoperate; we don't reinvent forecasting.
- **`tsfresh` / `pycatch22`** — NoGPU's extractors are Polars-native and far faster. catch22 features are clean-room reimplemented from Lubba et al. (2019), not vendored from the GPL `pycatch22`.

## Documentation

- [Documentation site](https://sovai-research.github.io/nogpu/)
- [Quickstart](https://sovai-research.github.io/nogpu/quickstart/) · [Installation](https://sovai-research.github.io/nogpu/installation/) · [Roadmap](https://sovai-research.github.io/nogpu/roadmap/)
- [Leakage & correctness-by-construction](https://sovai-research.github.io/nogpu/leakage/)
- [Contributing](https://github.com/sovai-research/nogpu/blob/HEAD/CONTRIBUTING.md) · [`AGENTS.md`](https://github.com/sovai-research/nogpu/blob/HEAD/AGENTS.md) (the contract for coding agents)
- [`llms.txt`](https://github.com/sovai-research/nogpu/blob/HEAD/llms.txt) (a compact machine-readable overview)

## License

NoGPU is distributed under the **Apache License 2.0**, retained from [functime](https://github.com/functime-org/functime), the upstream this work is derived from — see [`NOTICE`](https://github.com/sovai-research/nogpu/blob/HEAD/NOTICE) and [`LICENSE`](https://github.com/sovai-research/nogpu/blob/HEAD/LICENSE).

CAFE imputation (`cafe_impute` / `CafeImputer`) is powered by [`cafe-impute`](https://pypi.org/project/cafe-impute/) (MIT, Sov.ai), an optional dependency installed via the `cafe` extra.
