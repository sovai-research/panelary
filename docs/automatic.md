# From data to a model

Start with the job. NoGPU chooses how to read the data and which released
implementation to use. A table of sales might need a forecast, a missing
value filled or a change detected. You choose that part.

```python
from nogpu import ng

data = [30, 32, 34, 33, 42, 15, 11] * 20
print(ng.inspect(data))
print(ng.recommend(data, task="forecast", horizon=12))
future = ng.forecast(data, horizon=12)
```

The forecast currently uses `forecast_a`. It runs locally with the code
installed by `pip install nogpu`. Inspect `ng.models()` to see every
released choice and its optional dependencies. The [comparison table](user-guide/pyra/choosing.md)
shows other models to try and which names are reserved.

Use [`ng.profile`](profile.md) to examine the training history at a
cutoff. Forecasting, gap filling and prediction also support
[adaptive model selection](selection.md). With `policy="adaptive"`,
`ng.plan` and `ng.recommend` run historical fits. Use `ng.run` to get
both the output and the plan in one pass.

For calibration, lag models, event histories and frozen text features, see
[CPU models with explicit cutoffs](cpu-options.md). These opt-in calls are
separate from the nine registered plans.

## How inputs are read

| Data | Default interpretation | Override |
| --- | --- | --- |
| A list or one-dimensional array | One series, numbered from zero | Supply a table for dated observations |
| A matrix | Rows are steps for temporal calls and samples for table calls | `time_axis` sets the time dimension |
| A three-dimensional array | Entity, time, channel | Name the time axis or reshape before calling |
| A table with a time key | One history | Set `time` explicitly for unusual column names |
| A table with entity and time keys | One history per entity | Use `entity`, `time` and `columns` to select the keys and measurements |
| An unordered table | Independent rows for grouping, mapping and supervised fits | Declare `kind="table"` for an ambiguous table |

Use a mapping of columns, a Polars frame or series, a NumPy array or a
pandas table. An ambiguous key needs a name. Reshape higher-dimensional
inputs explicitly so the meaning of each axis is clear. A wide forecast
fits each channel separately. It does not learn cross-channel effects.

## A cutoff is a decision time

A sale can happen on Monday, arrive on Tuesday and be corrected on Friday.
For a decision on Wednesday use the value known then. A label may arrive
on a different schedule from the features.

```python
from nogpu import ng

orders = {
    "shop": ["A"] * 21 + ["B"] * 21,
    "day": list(range(21)) * 2,
    "posted": list(range(21)) * 2,
    "orders": [10, 15, 11, 13, 14, 6, 3] * 3 + [30, 28, 31, 29, 32, 12, 10] * 3,
}
decision = ng.plan(
    orders, task="forecast", horizon=2, season=7, columns=["orders"],
    entity="shop", time="day", available_at="posted", as_of=18,
)
print(decision["input"]["rows"])
with ng.receipt(show=False) as bill:
    forecast = ng.execute(decision, orders)
print(forecast)
print(bill)
```

Here `as_of` includes day 18. `available_at` names the publication
column. Recreate the window for **each** historical forecast. An updated
snapshot is suitable for the current decision but can contain corrections
unknown at an earlier date. A trailing feature uses the information available
to its own row. Use `ng.features(data, lags=3)` for the current value and two
lags of a series. Hold the target out of feature generation.

If series end on different dates, each forecast is made at its own end
date using only versions posted by then. With a common end date you can
request a later snapshot explicitly. Do not treat such a snapshot as a
decision made before the revisions were published.

For a supervised table use `ng.select(training, target="outcome", k=3)`.
Use `ng.predict(data, target="outcome")` to score rows with missing labels
or provide a separate `new_data` table. Dated fits require `as_of` and
a label release column named by `known_at`. Training decisions must precede
the cutoff and their labels must already be known. Use separate columns for
feature and label availability. Dated predictions score the cutoff row. Only eligible
training rows contribute to supervised summaries. A prediction plan tracks
the features of the rows to score separately. Choose the PyraBoost objective
with `ng.plan(data, task="predict", target="outcome", model_task="regression")`.

For a two-day target, try [paired prices or promotions](user-guide/pyra/boost.md#two-day-forecasts-with-prices-or-promotions).
Use `stabilize="drivers"` to combine the weekly regression with CatBoost,
or `stabilize="drivers_only"` to skip trees.

## Which calls can go into a live decision?

| Job | Use | Information boundary |
| --- | --- | --- |
| Predict later values | `ng.forecast` | History through each origin |
| Fill missing readings | `ng.impute` | Earlier observations after the initial learning period |
| Watch for an alarm | `ng.monitor` | Trailing history |
| Explain a recorded anomaly | `ng.detect` | The entire visible recording |
| Locate a past shift | `ng.change` | The entire visible recording |
| Group or map a sample | `ng.cluster`, `ng.reduce` | The supplied snapshot |
| Choose variables or predict | `ng.select`, `ng.predict` | Eligible training rows only |

`live=True` rejects retrospective detection and change analysis. For
live alerts use `ng.monitor(data, anomaly=True)`. Never feed retrospective
scores computed across the evaluation period into a backtest. Refit
preprocessing, selection and the estimator inside each training fold.

## What an agent can check

`ng.plan` prepares a decision without fitting a model. The JSON record
includes the detected structure, summary statistics, eligible data
fingerprints, options, model choice and package versions. `ng.execute`
checks the plan again before use. A changed snapshot or environment can
invalidate it. Inspect the named differences before creating a new plan.
Keep the plan local if column names or summaries are sensitive.

Use JSON settings and ISO dates for saved plans. For prediction plans
include rows to score without their labels in the same input. An empty
`missing` list describes the model dependencies. It does not guarantee the
data meet every fitting requirement. A plan is a consistency check. It cannot serve as
a sandbox. It does not impose a CPU deadline, make an accuracy guarantee
or send data to the benchmark site.

The [panel API](panels.md) gives access to all underlying transformations,
estimators and validation tools.

## Test the workflow before fitting

`ng.check_workflow` checks a declared sequence of plans. Each upstream
transform must use trailing history with `live=True`, and the clock must
move forward. A retrospective detector feeding a forecast is rejected
at the offending step. Supply every dependency. The check cannot discover
a precomputed feature that you omitted from the declaration.

```python
from nogpu import ng

values = [10, 14, 12, 18, 12, 7, 5] * 40
watch = ng.plan(values, task="monitor", live=True, as_of=260)
ahead = ng.plan(values, task="forecast", horizon=7, as_of=260)
ng.check_workflow(watch, ahead)
ng.audit(values, values[:261] + [999] * 10, task="forecast", as_of=260, horizon=7)
```

`ng.audit` runs both histories. It raises if their visible inputs, choices
or results differ. Alter future lengths, values, missingness, revisions
and membership when auditing a real feed.

For an upgrade, save `ng.trace(values, task="forecast", horizon=7)` as JSON
in each environment. Call `ng.compare(old, new)` on the loaded records.
It reports differences in settings, inputs, selection, environment and
predictions, including interval bounds. A difference may be as small as
floating-point rounding. Inspect it before drawing a conclusion.
