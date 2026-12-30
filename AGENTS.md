# AGENTS.md

Instructions for AI coding agents working on **NoGPU** (import name and PyPI
distribution `nogpu`). Human-facing docs live in `README.md`,
`CONTRIBUTING.md` and `docs/`; this file is the agent-facing contract.

## Project overview

NoGPU provides CPU models for series, tables, panels and arrays. The panel toolkit is an advanced interface. It is pure Python: the Rust
extension was dropped in 0.4.0 and the distribution is a single universal
`py3-none-any` wheel. It is derived from [functime](https://github.com/functime-org/functime)
(Apache-2.0) and retains that license; see `NOTICE`.

- **Names.** There is exactly one: the project is **NoGPU**, the PyPI
  distribution is `nogpu`, and the import is `nogpu`. The former names
  `polars_features` / `PanelKit` were retired in the 0.4.0 rename and must not
  come back, except where a document says that they are retired.
- Lead with `from nogpu import ng`. The lower-level panel API uses `import nogpu as pn`.
- NoGPU is standalone. Leave past Panelary distributions and tags intact.
- The nine released model generations live in `nogpu/ng.py`. Never repoint
  a pinned generation or introduce a new one by renaming an existing control.
  A new default needs independent comparisons against the current release,
  including failures and selection cost. Profile only what was visible at
  the cutoff. Replay changed futures in `tests/test_ng_release.py`.
- `ng.run` shares the fit and selection record. Adaptive forecast, impute
  and predict are opt-in. Compare only earlier released observations and
  preserve A under weak evidence. Test altered futures, exact replay and
  work counts for any change. See `docs/selection.md`.
- **Version.** `[project] version` in `pyproject.toml` and `__version__` in
  `nogpu/__init__.py` must agree. `llms.txt` states it too.
- Requires Python **>=3.10**. The only mandatory runtime dependencies are `numpy`
  and `polars>=1.33.0`; everything heavier is an optional extra.
- **This repository is public.** Keep customer names, private paths, unpublished
  results and notes about other projects out of code, docs, plans and commit
  messages.

## Setup

CI uses `uv`; do the same locally.

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev,recommended]"
```

`dev` brings ruff, mypy, pytest (with `pytest-xdist` and `pytest-benchmark`),
hypothesis, pandas, pyarrow and pre-commit. `recommended` is the
batteries-included set (`ml`, `scipy`, `seasonality`, `cafe`). `all` installs
every feature extra. There are 25 extras in total:

- features: `ml`, `scipy`, `progress`, `seasonality`, `forecasting`, `automl`,
  `lightgbm`, `catboost`, `xgboost`, `ann`, `fast`, `llm`, `gpu`, `viz`, `cafe`,
  `dimreduce`, `explain`, `schema`, `fuzzy`, `pyra`, `pyraboost`
- bundles: `recommended`, `all`
- toolchains: `docs`, `dev`

`nogpu/_internal/_deps.py` maps each optional module to its extra
(`_MODULE_TO_EXTRA`), so every `require(...)` install hint names a real extra.
Keep the two in step when you add one; `tests/test_dependency_drift.py` checks it.

`uv.lock` is **git-ignored on purpose**: this is a library, so resolution stays
unpinned. Do not check one in.

## Build, lint, type-check, test

```bash
make lint        # ruff check . && ruff format --check .
make typecheck   # mypy nogpu (config in pyproject.toml)
make test        # import checks first, then pytest -n auto --dist loadfile,
                 # without tests/test_forecasting.py
make check       # all three in sequence
```

Equivalently, without make:

```bash
ruff check . && ruff format --check .
mypy nogpu
pytest -q tests/test_import_hygiene.py
pytest -q -n auto --dist loadfile --ignore=tests/test_import_hygiene.py --ignore=tests/test_forecasting.py
```

**`make typecheck` is expected to exit 1 today**, so `make check` stops there and
the gates are usually run one by one. mypy reports about 1,000 errors over the
package. CI does not require zero. The job "Type-check (mypy)" in
`.github/workflows/ci.yml` is a **ratchet**: it fails only if the count on Python
3.10 exceeds `MYPY_BASELINE`, and prints a notice when the count drops. So *do not
increase the count*, lower the baseline when you clear errors, and never raise it.
New modules should have no errors at all.

Notes for iterating efficiently:

- `ruff` is effectively instant. Always run it. The version is pinned to 0.15.10
  in `pyproject.toml`, `.pre-commit-config.yaml` and `ci.yml`; change all three
  together.
- **Run the narrowest file first**, e.g. `pytest tests/test_factor.py -q`. The
  suite has about 5,900 tests and takes 14 to 27 minutes per CI job, so run all
  of it only before you finish.
- Use `--dist loadfile`, not `loadscope`: several modules build a shared panel
  fixture per file.
- `tests/test_import_hygiene.py` measures cold import time. Run it alone, before
  the parallel run, or busy workers will fail it.
- `tests/test_forecasting.py` is slow and runs in no CI job. Run it yourself when
  you touch `nogpu/forecasting/`.
- On a shared machine set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  VECLIB_MAXIMUM_THREADS=1` and use a small `-n`.

`make venv` creates `./.venv`; the Makefile then prefers `uv pip` when `uv` is
on PATH and a venv is present, falling back to plain pip otherwise. For the docs
site: `make docs-deps`, then `make docs` (strict: any warning is an error) or
`make docs-serve`.

## Tests

- Flat layout: `tests/test_<area>.py`. Follow the existing naming when adding
  files (e.g. `tests/test_detect_bsadf.py`, `tests/test_econ_ivx.py`).
- `testpaths = ["tests"]`, `addopts = "-ra --strict-markers --strict-config"`.
  `--strict-markers` means **an unregistered marker is an error**: register
  new markers in `[tool.pytest.ini_options] markers` before using one.
- Registered markers: `slow`, `benchmark`, `multivariate`.
- A test that needs an optional dependency guards itself with
  `pytest.importorskip(...)`, because CI also runs the suite on the bare core.
- Packaging guardrails are ordinary pytest files and run locally:
  `tests/test_import_hygiene.py`, `tests/test_dependency_drift.py`,
  `tests/test_wheel_guardrails.py`. If you add a dependency or change
  packaging, run these.

## The correctness contract (the thing that matters most)

NoGPU's value proposition is correctness-by-construction. Every operation
must respect two contracts (see `docs/leakage.md`, `CONTRIBUTING.md`):

- **`panel_safe`**: within-entity operations stay inside their entity and run
  in time order: `.over(entity_col)` on a time-sorted panel. One entity's data
  must never leak into another's.
- **`leakage_safe`**: cross-sectional ops are per-date (`.over(time_col)`),
  and anything with a `fit` step is fit **per fold on training data only**,
  never globally, never on the test fold.

Public transformers subclass `nogpu.core.protocol.PanelTransformer`
and **must set `panel_safe` / `leakage_safe` class attributes**.

Additional hard invariants. Code and tests refer to them by number, so do not
renumber them:

1. **Prefix invariance**: `f(x[:T])[t] == f(x[:T+k])[t]` for all `t <= T`. No
   quantity may depend on `len(x)`: not window sizes, thresholds, lag orders,
   nor normalisation constants.
2. **Determinism**: no unseeded RNG; RNG takes an explicit `seed: int`.
3. **float64 everywhere**: upcast Float32 Polars columns before accumulating.
4. `np.linalg.solve(A, b[..., None])[..., 0]`, never `solve(A, b)` (NumPy 2.0
   mis-solves when `p == batch size`).
5. **Never `rolling_map`** (measured ~249x penalty). Prefer native rolling
   expressions; `map_batches` per group is the escape hatch.

A method that has to read the whole series, such as a smoother or a retrospective
detector, is allowed only when it says so in its docstring and is not marked
`leakage_safe`.

When you change anything in this area, state which contract it touches and add
a test that fails under a deliberately leaky implementation. There are existing
leakage regression suites to model on: `tests/test_leakage.py`,
`tests/test_detect_leak_safety.py`, `tests/test_explain_leakage.py`,
`tests/test_econ_features_leakage.py`, `tests/test_reduce_factor_leakage.py`.

## Conventions

- **Panel keys.** `PanelFrame(df, entity="ticker", time="date")`; accessors are
  `.entity_col` / `.time_col`. Use those names for parameters and locals: the
  codebase says `entity` / `time` (constructor kwargs) and `entity_col` /
  `time_col` (attributes), not `id`/`ts`/`group`.
- **The golden path.** Each workflow stage has one top-level verb on the `pn`
  namespace: `pn.impute`, `pn.features`, `pn.select`, `pn.reduce`,
  `pn.cluster`, `pn.regression`, `pn.causal`, `pn.bubbles`. Each fronts the
  subpackage that does the work (`nogpu/_internal/_verbs.py`).
- **Expression namespaces.** `pl.col(...).panel`, `.xs`, `.ts` and `.catch22` are
  registered with Polars. The expression forms carry **no grouping of their own**:
  the caller adds `.over(entity)` after a `.panel` or `.ts` operator and
  `.over(time)` after an `.xs` operator. The frame forms, `df.panel.<op>(...)` and
  `df.xs.<op>(...)`, take the key as a required `over=` argument. Typed stubs for
  `.panel` and `.xs` live in `nogpu/namespaces/*.pyi` and ship in the wheel.
- **Operator registry.** New operators register a `FeatureSpec` via
  `nogpu.registry.register_feature`. The spec carries the safety contract
  *and* provenance/license. `import nogpu` registers 79 today (`ts`=47,
  `xs`=11, `econ`=8, `factor`=4, `panel`=4, `label`=3, `sample`=2); `covariance`
  (8), `evolve` (52) and `shape` (10) add theirs on first use.
  `registry.audit()` lists specs with a missing contract, missing provenance or a
  non-permissive license; `tests/test_registry_conformance.py` runs the operators
  against what their specs claim.
- **Lazy imports.** `import nogpu` must stay fast and load only numpy and
  polars. Heavy subpackages are listed in `_LAZY_SUBMODULES` in
  `nogpu/__init__.py` and resolve on first use.
- **Optional dependencies.** Import them **inside the function that needs
  them**, and route the import through `nogpu._internal._deps.require`:

  ```python
  from nogpu._internal._deps import require
  sklearn = require("sklearn", feature="mrmr selection")
  ```

  `require()` turns a missing dependency into an actionable
  `pip install 'nogpu[ml]'` message. `_deps.py` must keep its
  zero-third-party-import property. Do **not** add a top-level
  `import sklearn` / `import scipy` to any module.
- **Typing.** The package ships `py.typed`. Annotate all public signatures.
- **Docstrings.** NumPy style with `Parameters` / `Returns` / `Raises`.
- **Changelog.** User-visible changes get an entry in `CHANGELOG.md`.

## The Pyra models (`nogpu/pyra`)

Fast CPU models for everyday jobs, developed and measured at
[NoGPU](https://nogpu.ai). Each has a class and, except PyraBoost, a function
that takes a panel. `nogpu/pyra/__init__.py` is the list of public names and
loads each model on first use.

| Module | Class | Panel function |
| --- | --- | --- |
| `_impute` | `PyraImpute` | `pn.pyra.impute` |
| `_cluster` | `PyraCluster` | `pn.pyra.cluster` |
| `_map` | `PyraMap` | `pn.pyra.map` |
| `_forecast` | `PyraForecast` | `pn.pyra.forecast` |
| `_detect` | `PyraDetect`, `PyraMonitor` | `pn.pyra.detect`, `pn.pyra.monitor` |
| `_change` | `PyraChange` | `pn.pyra.change` |
| `_select` | `PyraSelect` | `pn.pyra.select` |
| `_boost` | `PyraBoost` | |

Shared helpers are `_array.py` (checking and prefix sums) and `_frame.py`
(reading a panel and giving the same container back). Guides are in
`docs/user-guide/pyra/`. SciPy comes with the `pyra` extra; PyraBoost needs
`pyraboost`, which adds CatBoost and pandas.

Rules for changing one:

- **The default is the measured configuration.** The settings a user gets without
  asking must keep giving the numbers that were measured. A better idea becomes a
  named option first, and a new default only after it has been measured.
- **Golden values guard this.** `tests/test_pyra_<module>.py` holds outputs taken
  from the original implementation. If one moves, the change is wrong until shown
  otherwise. Never regenerate a golden value to make a test pass.
- **State no score that is not on <https://nogpu.ai>**, in code, docs, changelog or
  commit messages. That covers accuracy, speed and rank. Link to the page instead
  of copying a number that will go stale.
- **Say whether a model is point in time.** Some read the whole series. The
  docstring says which under `Leak-safety`, and a test shows it.
- **A new panel function carries `@billed("PyraName")`** from
  `nogpu/_internal/_meter.py`, so that `pn.receipt` can list it. The mark adds one
  frame: count it in the `stacklevel` of a warning.
- `tests/test_pyra_contract.py` checks what all of them promise: a runnable
  example, `data` first and the rest by name, a light import, and no private
  notes in the source.

## Pre-commit

`.pre-commit-config.yaml` runs `ruff`, `ruff-format`, `check-yaml`,
`check-toml`, `check-added-large-files`, `end-of-file-fixer`,
`trailing-whitespace`, `nbstripout` and `validate-pyproject` on each commit.

- The **mypy hook is opt-in** (`stages: [manual]`), because the package is not
  clean yet. Run it with
  `pre-commit run --hook-stage manual mypy --all-files`.
- **commitizen-branch** runs only if you install the `pre-push` hook. It checks
  for [Conventional Commits](https://www.conventionalcommits.org/):
  `feat(scope): …`, `fix(scope): …`, `docs: …`, `chore: …`.

## Planning convention

Larger work is specified as a markdown plan in `plans/`, and moves through
two stages with `git mv`: `plans/todo/` and `plans/done/` (implemented). Do not
implement from a file that says it still needs a contract or a decision.
`plans/done/detect-build-contract.md` is a good template: hard invariants, a
per-file ownership table, and explicit dependency limits. If you are handed a
plan file, treat it as the spec and only touch the files it assigns to you. Where
plans overlap, `plans/todo/00-cross-plan-coordination.md` decides.

## What NOT to do

- Do **not** rename the `nogpu` package or its public APIs. That is a breaking
  change that needs an explicit decision, not a refactor.
- Do **not** add a mandatory dependency. `numpy` + `polars` is the entire
  required footprint; anything else goes behind an extra and `require()`.
- Do **not** import optional deps at module top level. It breaks the bare-core
  install that `tests/test_import_hygiene.py` and the CI extras matrix defend.
- Do **not** copy code from copyleft (GPL/AGPL) upstreams. Contributions are
  **clean-room**: catch22 features, for example, are reimplemented from Lubba et
  al. (2019), not taken from `pycatch22`. Record `source` and `license` on the
  `FeatureSpec`.
- Do **not** reintroduce Rust or a compiled extension.
  `tests/test_wheel_guardrails.py` asserts the wheel is `py3-none-any` with no
  compiled artifacts.
- Do **not** use `rolling_map`, unseeded RNG, or any window/threshold that
  depends on total series length.
- Do **not** fit a scaler, selector, or estimator on the full sample when it
  will be evaluated per fold.
- Do **not** loosen a tolerance, skip a test or raise a budget to turn CI green.
  Find out what failed first. A job that shows no steps and no log never got a
  machine from GitHub; `.github/workflows/rerun-lost-jobs.yml` starts it again.
