# Let earlier results choose a model

Use `policy="adaptive"` to try a small local comparison on data available at
the decision. Without that argument the nine automatic calls still use their
pinned Generation A models. NoGPU never looks up an online leaderboard while
fitting. The alternatives are part of the installed package.

```python
from nogpu import ng

data = [2, 10, 5, 7] * 18 + list(range(60))
out, plan = ng.run(
    data, task="forecast", horizon=3, policy="adaptive", as_of=71,
)
print(plan["input"]["profile"]["value"]["period"])  # 4
print(plan["selection"]["selected"])                # seasonal
print(plan["selection"]["scores"][0]["wins"])
print(out["mean"].to_list())                         # [2.0, 10.0, 5.0]
```

At step 71 the cycle has repeated exactly. The next values in this example
break the cycle. No method using only the prefix could know that in advance.
Change `as_of` to 19 to see the fallback on a short history, then to 131
to see how the comparison responds to the new pattern.

## What gets compared

| Task | Pinned reference | Other candidates | Evidence for the decision |
| --- | --- | --- | --- |
| `ng.forecast` | `forecast_a` | Last value, drift, mean, seasonal repeat | Mean absolute error on earlier horizons for each series |
| `ng.impute` | `impute_a` | Last observation, weighted history | Earlier artificial outages of the same age in that channel |
| `ng.predict` | `predict_a` | Ridge, mean or majority class | Later blocks of released training examples |
| Cluster, reduce, monitor, detect, change, select | Respective `_a` call | Fixed only | No adaptive comparison ships for these tasks |

The pinned functions reject `policy="adaptive"`. A candidate such as
`seasonal` is a rule inside the comparison. It has no new generation name.
Use `ng.models()` to inspect supported policies and install extras.

## Forecasting

```python
from nogpu import ng

x = [10, 20, 15, 30, 20, 8, 4] * 24
forecast = ng.forecast(x, horizon=7, season=7, policy="adaptive")
choice = ng.recommend(x, task="forecast", horizon=7, season=7, policy="adaptive")
print(choice["selected"], choice["work"])
```

For a horizon of `h` steps, reserve six successive blocks of `h` readings,
leaving at least 16 earlier observations. Each trial fits the installed
model on its own expanding history. A dated replay reconstructs the
reports published by that decision, including versions later corrected.
The trial must hit the actual timestamps in the available history.
Overlapping blocks, irregular timestamps and missing comparisons can
leave too little evidence. In that case the reference stays in place.

The controls repeat the last value, extend the slope between the first and
last readings, or repeat the historical mean. When `season` exceeds one,
use it as the candidate period. Otherwise estimate the period from the
**first training prefix only** using the [profile diagnostics](profile.md).
The repeat needs at least two complete cycles. The installed reference
uses its ordinary arguments throughout.

To replace the reference, a candidate needs over 5% lower mean absolute
error and a strict win in at least four of the six blocks. The lowest
qualifying error wins. The choice can differ across entities and target
columns. The score record uses a zero-based entity index in sorted output
order. A panel summary can read `mixed`.

The selected controls show a symmetric range using the largest absolute
validation error at each forecast step. It can collapse to zero after a
perfect repeat. These are descriptive ranges estimated on the same small
sample used to choose the model. Check coverage on later data before use.
The reference keeps its original intervals.

## Filling missing values

```python
from nogpu import ng

readings = [float(t % 12) for t in range(160)]
readings[128:130] = [None, None]
filled, record = ng.run(readings, task="impute", warmup=64, policy="adaptive")
print(record["selection"]["counts"])
print(filled.slice(128, 2))
```

A fixed warm-up fits the reference once per eligible entity. A separate
replay hides four positions inside each block of 12 after warm-up.
Only genuine readings hidden **before** a real gap can be scored. At
each gap, compare the last 32 matched errors for its age (one, two,
three or at least four steps). Use the lowest mean absolute error.
Ties favour the reference. Fewer than four comparable trials or no
observation in the last 96 positions keeps the reference. Gaps in the
warm-up and unsupported channels can stay empty.

This policy uses only versions available by each row's own event time.
Late reports and corrections cannot revise earlier fills. A missing event
needs an explicit row with a missing value. The policy does not create
rows for absent timestamps. The final counts and scores summarize past
decisions. An earlier fill never consults that summary.

## Predicting numbers or classes

Use `pip install "nogpu[pyraboost]"` and see the
[supervised comparison](predict-choice.md). Dated training examples need
a decision clock and a label release clock. For an undated table the order
of the labelled rows determines the expanding comparisons. Withhold
future rows yourself if there is no clock.

## Replay and cost

Use `ng.run` to get the output and record in one pass. `ng.plan` and
`ng.recommend` also run the historical comparisons when you opt in.
`ng.execute` rechecks a saved plan, including versions, training values,
queries and routing evidence. It reruns the comparison. Keep the plan
local as it contains column names, scores and descriptive statistics.
For prediction plans, put unlabelled rows in the input.

```python
from nogpu import ng

past = [2, 10, 5, 7] * 18
opts = dict(task="forecast", horizon=3, policy="adaptive", as_of=71)
ng.audit(past + [0], past + [1000000], **opts)
out, plan = ng.run(past, **opts)
assert ng.execute(plan, past).equals(out)
```

`work.fits` counts native model fits needed for a run including final
readout, `work.matched` counts matched observations, and `work.controls`
counts control evaluations. One complete forecast comparison on a single
series uses seven native fits. The native final fit supplies the calendar
and fallback even when a control wins. Grouped panel fits can share a
calendar. Distinct end dates and multiple targets add work. Use
`ng.receipt` to measure the full call on your own machine.

The goal is the strongest reproducible CPU result for each job. Local
validation can pick a worse model. A default change requires independent
data, a comparison with fixed alternatives, failure accounting and the
cost of selection. Keep the final evaluation period outside all profiling,
rule design and candidate selection.
