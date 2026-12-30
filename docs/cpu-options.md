# CPU models with explicit cutoffs

These options are available from `from nogpu import ng` in NoGPU 0.9.
They do not replace any [automatic model or pinned generation](automatic.md).
You choose the method and its settings. Keep each decision’s data, release
clock, settings and installed version when replaying results.

## Which observations count?

| Call | Information the method uses | What to check |
| --- | --- | --- |
| `ng.history_features` | Events and revisions published strictly before each decision | Events at the decision time are excluded |
| `ng.fill_history` | Genuine past readings within one entity | Keep a row for every missing step |
| `ng.score_trajectory` | A frozen training history and a trailing window | First scores are null during training |
| `ng.calibrate_forecast` | Complete past forecast errors by horizon | Refit at each historical origin |
| `ng.fit_lags` | Released observations and targets before the first forecast | Use one regular series with a constant delay |
| `ng.text_features` | The supplied training documents only for vocabulary and weights | Recreate both matrices per training fold |
| `ng.token_head` | A fixed matrix of token contributions | Quantisation can change a floating-point label |
| `ng.grouped_leaves` | A fitted forest with matching inputs inside each group | Compare leaf IDs and measure the entire workload |

## Join events without using their final revisions

An event took place on day one. Its value was corrected on day four.
The earlier decision must keep the original value. Here the day-four
decision also excludes the correction, since releases must precede
the decision strictly.

```python
import polars as pl
from nogpu import ng

queries = pl.DataFrame({"shop": ["A", "A", "A"], "day": [2, 4, 5]})
events = pl.DataFrame({
    "shop": ["A", "A"], "day": [1, 1],
    "posted": [1, 4], "units": [8, 11],
})
history = ng.history_features(
    queries, events, entity="shop", time="day", available_at="posted",
    column="units", window=8,
)
assert history["units_last"].to_list() == [8, 8, 11]
```

The output retains decision order. The window counts distinct event times,
including withdrawals. A missing revision removes the old value from the
count, mean and last observed value. Give all clocks the same precision.
For historical outcomes, use their actual publication times.

## Fill gaps and score unusual windows

```python
from nogpu import ng

filled = ng.fill_history([2.0, 5.0, None, None], method="last", window=1)
assert filled["value"].to_list() == [2.0, 5.0, 5.0, None]

readings = [1.0, 2.0, 3.0, 2.0] * 60 + [12.0]
scores = ng.score_trajectory(readings, history=200, window=8)
assert scores["anomaly_score"][:200].null_count() == 200
```

Use `method="weighted"` for inverse squared age weights and optionally
`season=` for a known cycle. A fill never becomes a fresh observation.
An expired history leaves a null. The trajectory score separates unusual
state from unexplained residuals, freezing both the scale and the basis
after training. It needs finite values. For alerts, reserve a later
calibration block to set a threshold before scoring new outcomes.

Both calls accept `entity`, `time`, `columns`, `as_of` and `available_at`.
A row must already be available at its event time. Late versions are
excluded, so represent a known gap with a timely null row. Use
`history_features` when a later decision must incorporate that revision.

## Recalibrate a forecast without changing its mean

```python
from nogpu import ng

sales = [30, 32, 34, 33, 42, 15, 11] * 24
forecast = ng.calibrate_forecast(
    sales, horizon=4, season=7, windows=16, delay=2,
)
assert forecast.height == 4
```

The default point is `forecast_a`. The bounds use the ordered absolute
errors of earlier non-overlapping forecasts, separately at each step.
An origin contributes only after every outcome and the extra delay have
passed. The 80% target is empirical. Coverage can drift. Check width
and misses together on untouched dates.

Use one regularly spaced history. Supply at least
`max(4, 2 * season) + windows * horizon + delay` rows for the default.
For revised data, pass the original event and publication clocks and
an inclusive `as_of`. Every historical fit resolves its own vintage.
Incomplete historical versions raise an error.

Compare `point="last"` with `point="recent"` or `point="weighted"`.
The latter two compare the native forecast, persistence, seasonal
repeat and a level-adjusted repeat over eight earlier forecast blocks.
They choose the smallest past mean absolute error or blend by its
inverse, respectively. That adds fitting work at each historical origin.
They need at least `max(4, 2 * season, season + horizon) +
(windows + 8) * horizon + 2 * delay` observations. Use a fresh test set
to compare options before changing a production choice.

## Fit once and advance only the inputs

```python
from nogpu import ng

series = [20, 24, 28, 24, 26, 12, 10] * 30
frozen = ng.fit_lags(series, origin=168, season=7, delay=2, model="prior")
assert frozen.predict(series, origin=168) == frozen.predict(series[:166], origin=168)
print(frozen.setting)
```

The origin is the zero-based index being predicted. With a two-step delay
the newest released index is 165 at decision 168. Both features and training
labels stop there. The fitted model cannot be used for an earlier decision.
Advance the origin to provide newly released lag inputs without refitting.

The default ridge uses eight differences. The prior option compares three
preselected ridge configurations for cycle lengths 7, 24 or 52.
Three forward validation windows select one configuration using only
outcomes available at fit time. Each scaler is fitted on its own fold.

Install `pip install 'nogpu[ml]'` for the tree options. Compare
`model="tree"` and `model="distilled"`. The latter fits a small tree on
a blend of actual outcomes and predictions from forests trained strictly
before each block. Earlier warm-up targets keep their actual values.
Charge all three teacher fits when comparing total cost.

Only use this interface on one finite series with a fixed release delay.
It cannot reconstruct missing vintages or variable release times.

## Add text without an automatic download

```python
from nogpu import ng

train, test = ng.text_features(["blue mug", "green cup"], ["green mug"])
assert train.shape[1] == test.shape[1]
head = ng.token_head([[1.0, 0.0], [0.0, 1.0]])
assert head.predict([[0, 0, 1]], split=True).tolist() == [0]
```

The two examples are independent. The first combines word and character
TF-IDF in dense float64 matrices. Limit the vocabulary with `max_features`
per block. Supply `train_vectors` and `vectors` from the same frozen
encoder to add a semantic block. You are responsible for the encoder’s
training cutoff and the training split.

The second takes a fixed token-by-class matrix, for example the product
of an embedding table and the weights of a bias-free linear classifier.
Your token IDs must follow the training tokenizer. Splitting an INT16
table reads low bytes only for possible winners. It preserves the direct
integer label, including ties. Check precision against your original model
before use. This operation does not return probabilities.

## Check where a forest repeats work

```python
from nogpu import ng
from sklearn.ensemble import ExtraTreesRegressor

forest = ExtraTreesRegressor(n_estimators=3, random_state=42).fit(
    [[0, 1], [0, 2], [1, 1], [1, 2]], [1, 2, 4, 5],
)
scenarios = [[1, 3], [1, 4]]
run = ng.grouped_leaves(scenarios, forest=forest, group_size=2, shared=[0])
assert (run.leaves == forest.apply(scenarios)).all()
```

Use `nogpu[ml]` and a numeric RandomForest or ExtraTrees estimator
trained on eligible data. Mark only columns that agree within each
adjacent group. An invalid shared feature raises an error. Predicate
counts exclude sorting, input checks, masks and memory traffic.
Fewer comparisons alone do not establish lower latency.
