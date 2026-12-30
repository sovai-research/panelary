# Installation

Make a fresh Python environment and install NoGPU from
[PyPI](https://pypi.org/project/nogpu/).

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install nogpu
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip install nogpu
```

In a uv-managed project, use `uv add nogpu` instead.

## Which install do I need?

`pip install nogpu` is enough to forecast, impute, monitor, detect, find
changes, build features and select columns. Use `pip install "nogpu[pyra]"`
for clustering and dimension reduction. Prediction with PyraBoost needs
`pip install "nogpu[pyraboost]"`. The extra is the same for every generation
of a task. [Try a first call](automatic.md).

## Requirements

- **Python 3.10 or newer**, on Linux, macOS or Windows.
- **NumPy and Polars** (1.33 or newer) install automatically.
- **Pure Python** since 0.4.0: the distribution is a single universal `py3-none-any` wheel, so
  there is no compiler, no Rust toolchain and no platform-specific build. It installs the same
  way on every OS and every supported Python.
- **No GPU.** Everything runs on an ordinary CPU; the `gpu` extra is optional.

## Extras

The core install covers panels, features and leakage checks. Anything that needs a heavier
library sits behind an extra. If one is missing, the error names the extra to install.

Keep the quotes: some shells read the square brackets as a pattern.

```bash
python -m pip install "nogpu[recommended]"     # the usual choice
python -m pip install "nogpu[ml,scipy,cafe]"   # or pick your own
```

### Bundles

- `recommended` — `ml`, `scipy`, `seasonality` and `cafe`. This is the everyday install: it
  covers the estimators, selection, reduction, clustering and scientific kernels that most of
  the documentation assumes.
- `all` — every feature extra below, including the boosters and LLM paths. It is a large
  download. The `gpu` extra is included on Linux only, where its wheels exist.

### Feature sets

| Extra | Pulls in | Unlocks |
| --- | --- | --- |
| `ml` | scikit-learn | Panel estimators, feature selection, reduction, clustering |
| `scipy` | scipy | Scientific kernels in feature extractors, catch22, evaluation, metrics |
| `cafe` | cafe-impute (MIT, Sov.ai) | CAFE imputation: `cafe_impute` / `CafeImputer` |
| `seasonality` | holidays | Calendar/holiday seasonality effects (Fourier terms need nothing) |
| `explain` | shap, shapiq | Attribution fallbacks in `nogpu.explain` for non-booster models, plus any-order Shapley interactions |
| `dimreduce` | umap-learn | Non-linear reduction (`reduce.PanelUMAP`); PCA/SVD/FA/NMF only need `ml` |
| `pyra` | scipy | The [Pyra models](./user-guide/pyra/index.md): eight fast models for one CPU |
| `pyraboost` | scipy, catboost, pandas | `PyraBoost`, the ninth |
| `viz` | plotly | Plotting utilities |
| `llm` | openai, anthropic, tiktoken, tenacity | LLM-powered forecast analyst |
| `gpu` | cudf-polars-cu12 | Polars GPU engine (`.collect(engine="gpu")`); Linux with CUDA 12 |
| `fast` | numba | Optional JIT acceleration for the CUSUM change-point kernel and other loops |
| `schema` | dataframely | Declarative schemas for `nogpu.quality` (the default validator needs nothing) |
| `fuzzy` | rapidfuzz | Faster fuzzy string matching for `nogpu.clean` (a NumPy fallback is built in) |
| `progress` | tqdm | Progress bars in forecasting loops (a no-op without it) |

### Modelling back-ends

| Extra | Pulls in | Unlocks |
| --- | --- | --- |
| `lightgbm` / `catboost` / `xgboost` | the matching booster | Gradient-boosting back-ends for forecasting and panel models |
| `forecasting` | flaml, tqdm | Legacy autoregressive forecasting (functime-derived) with hyper-parameter tuning |
| `automl` | flaml[automl], lightgbm | The FLAML AutoML forecasting path |
| `ann` | pylance | Approximate-nearest-neighbour reduction in `forecasting.lance` |

### Toolchain

| Extra | Unlocks |
| --- | --- |
| `dev` | Development / CI tooling: ruff, pytest, hypothesis, mypy, pre-commit, pytest-xdist, pytest-benchmark |
| `docs` | The MkDocs Material toolchain that builds this site |

Both are for working on NoGPU itself, from a clone of the repository. See
[Contributing](./developer-guide/contributing.md).

!!! note "Quickstart dependencies"
    Install `recommended` for the full [Quickstart](./quickstart.md), including
    CAFE imputation and scikit-learn validation.

## Verify your install

```python
import polars as pl
import nogpu as pn

print("NoGPU", pn.__version__)

df = pl.DataFrame(
    {"ticker": ["A", "A", "B", "B"], "day": [0, 1, 0, 1], "close": [1.0, 2.0, 3.0, 4.0]}
)
panel = pn.PanelFrame(df, entity="ticker", time="day").sort_panel()

# A causal within-entity op — passes the leak-safety check.
pn.assert_no_lookahead(
    pl.col("close").panel.zscore(window=2).over("ticker").alias("z"),
    panel,
)
print("OK:", panel.feature_cols)   # OK: ['close']
```

If this prints the version and `OK: ['close']` with no errors, NoGPU is installed
correctly. Continue with the [Quickstart](./quickstart.md).
