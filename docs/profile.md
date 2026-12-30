# Profile a training snapshot

Use `ng.profile` when you want to understand the data available at a particular
decision. The result extends [`ng.inspect`](automatic.md) with missingness,
sparsity, variation across entities and evidence of repeated patterns. It is
a JSON-compatible dictionary. Calling it does not fit or change a model.

```python
from nogpu import ng

sales = [12, 14, 17, 15, 20, 6, 3] * 8
p = ng.profile(sales, task="forecast", as_of=41)
s = p["profile"]["value"]
assert p["rows"] == 42
assert s["period"] == 7
assert ng.profile(sales[:42], task="forecast") == p
```

## Keep each decision separate

Here the first observation is step zero. The cutoff includes step 41.
Recompute the profile at **every** historical decision. Without a cutoff,
supply only the data available to that decision. An unordered matrix has
independent rows by default. Choose a temporal task or set `time_axis` to
treat the rows or columns as time. A tensor defaults to entity, time, channel.

For dated observations, `available_at` tells NoGPU when each version arrived.
A forecast profile uses the latest version visible at the specified cutoff.
If different entities have different forecast origins, profile each origin
with its own cutoff. An earlier origin cannot use a later revision.

For prediction and feature selection, pass `target`. This also selects the
prediction rules when `task="auto"`. The summary excludes the target and
unlabelled rows. Dated training examples must have a decision before
`as_of`, features published by their own decision and a label released
after that decision and by `as_of`.

```python
from nogpu import ng

orders = {
    "day": [1, 2, 3, 4],
    "posted": [1, 2, 3, 4],
    "settled": [2, 4, 5, None],
    "units": [5, 7, 90, 100],
    "returned": [False, True, False, None],
}
p = ng.profile(
    orders, task="predict", target="returned", time="day",
    available_at="posted", known_at="settled", as_of=4,
)
assert p["columns"] == ["units"]
assert p["rows"] == 2
assert p["profile"]["units"]["mean"] == 6
```

The example on day three has an outcome recorded in the source but that
outcome only becomes available on day five. Day four is the prediction row.
Neither affects the training summary.

## Read the result

The shape and column summaries cover **all eligible rows**. Keys, release
clocks and the target are excluded from feature counts. The output includes
column names and numeric summaries, so review it before sharing.

| Field | Meaning |
| --- | --- |
| `ordered` | Whether the task or input identifies an order in time |
| `dimensions`, `numeric_dimensions` | Feature count and numeric feature count |
| `min_length`, `median_length`, `max_length` | Number of retained rows per entity. Independent samples have length one |
| `profile[name]["missing_fraction"]` | Share of rows with a null or non-finite value |
| `zero_fraction` | Share of finite numeric observations equal to zero |
| `scale` | Population standard deviation of finite numeric values |

For ordered data, NoGPU computes additional diagnostics separately within
each entity. `entities_profiled` gives the number studied, up to 64 by a
fixed-seed hash of the eligible entity keys. The sample can change across
Polars versions. Each sampled history has equal weight. Undefined statistics
return `None` and do not enter medians.

| Field | Meaning |
| --- | --- |
| `regular_fraction`, `regular` | Share of histories with equal time intervals and whether all such checks passed. A check needs three timestamps |
| `within_scale`, `between_scale` | Median of entity scales and population standard deviation of entity means |
| `trailing_missing`, `max_trailing_missing` | Median and maximum count of consecutive missing rows at the end of each history. Absent timestamps contribute no rows |
| `trend` | Median correlation of observed levels with position in time |
| `lag1` | Median correlation between consecutive observed levels. A missing row breaks the pair |
| `period`, `strength` | Repeating interval in steps and median repeat score among supporting entities |
| `period_fraction` | Share of all sampled entities voting for the most common period, including when there is no majority |

Trend, lag correlation and period use up to the latest 512 positions of
regular histories. Correlations require three usable pairs. For a period,
the window needs at least 12 positions, no missing observations and three
cycles. The search covers lags 2 through 128. It compares variation in
lagged differences with twice the variance after linear detrending. An
exact repeat with linear drift scores one. A peak needs a score of at least
0.80 after a dip to 0.30 or lower. When peaks are within 0.02 of the best
score, the shortest interval wins.

A reported period requires a strict majority of sampled histories. Calendar
months can have unequal elapsed durations. Use an explicit month index if
one step should mean one calendar month. Treat a repeated pattern as a
hypothesis and evaluate any model choice on later, held-out decisions.
