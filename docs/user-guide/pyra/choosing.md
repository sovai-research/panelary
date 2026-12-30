# Choosing a model

A forecast for a shop that closes every Sunday has an obvious rival. Copy the
same weekday from last week. A model that beats this rule on one shop might
lose on another. Here is how to compare them and keep the choice reproducible.

## Choose a generation

The first two columns are callable in NoGPU 0.8.0. B and C show how major
successors will be named. A new generation has to earn its place in a
comparison against the incumbent. Neither an extra parameter setting nor a
competing package gets a generation letter.

| Automatic | Generation A · available | Generation B · reserved | Generation C · reserved |
| --- | --- | --- | --- |
| `ng.forecast()` | `ng.forecast_a()` | `ng.forecast_b()` | `ng.forecast_c()` |
| `ng.impute()` | `ng.impute_a()` | `ng.impute_b()` | `ng.impute_c()` |
| `ng.cluster()` | `ng.cluster_a()` | `ng.cluster_b()` | `ng.cluster_c()` |
| `ng.detect()` | `ng.detect_a()` | `ng.detect_b()` | `ng.detect_c()` |
| `ng.predict()` | `ng.predict_a()` | `ng.predict_b()` | `ng.predict_c()` |
| `ng.reduce()` | `ng.reduce_a()` | `ng.reduce_b()` | `ng.reduce_c()` |
| `ng.select()` | `ng.select_a()` | `ng.select_b()` | `ng.select_c()` |
| `ng.change()` | `ng.change_a()` | `ng.change_b()` | `ng.change_c()` |
| `ng.monitor()` | `ng.monitor_a()` | `ng.monitor_b()` | `ng.monitor_c()` |

The automatic choice stays fixed unless you opt in to
[adaptive selection](../../selection.md) for forecasting, imputation
or prediction. Inspect [the eligible history](../../profile.md)
before comparing models. A future release
can promote a successor without changing the pinned call. A rule for short
series, long seasonal histories or heterogeneous panels must first beat
the fixed default on independent sources, including the cost of inspecting the
input. The library never reads an online leaderboard while fitting.

```python
from nogpu import ng

history = [3, 6, 9, 4, 2, 8, 1] * 20
print(ng.recommend(history, task="forecast", horizon=12))
pinned = ng.forecast_a(history, horizon=12)
```

Save the data snapshot, cutoff, settings, seed and exact dependency versions
for a faithful replay. See [automatic inputs and plans](../../automatic.md).

## Three choices for each task

Start with the linked Pyra guide. The other columns include independent methods,
simple rules and variations of the same model. They are comparison ideas.
The [NoGPU results](https://nogpu.ai) show which comparisons have been run.
Some alternatives require separate software.

| Task | Start here | Compare with | Also try |
| --- | --- | --- | --- |
| [Forecast](https://nogpu.ai/d/fc) | [PyraForecast](forecast.md) | Dynamic optimised theta | AutoETS |
| [Fill gaps](https://nogpu.ai/d/imp) | [PyraImpute fast](impute.md) | PyraImpute balanced | CAFE |
| [Group rows](https://nogpu.ai/d/clu) | [PyraCluster](cluster.md) | Ward linkage | K-means |
| [Find anomalies](https://nogpu.ai/d/ad) | [PyraDetect with a normal prefix](detect.md) | Syntropic | PyraDetect without a prefix |
| Predict values | [PyraBoost](boost.md) | CatBoost | LightGBM |
| [Reduce dimensions](https://nogpu.ai/d/dr) | [PyraMap](map.md) | openTSNE | UMAP |
| [Select columns](https://nogpu.ai/d/fs) | [PyraSelect](select.md) | CatBoost importance | A decision tree |
| [Find changes](https://nogpu.ai/d/cpd) | [PyraChange](change.md) | Binary segmentation | CLaP |
| Monitor a stream | [PyraMonitor](monitor.md) | A fixed threshold | A moving average alarm |

For a fair comparison, give each competitor the same information. For example,
a detector told which readings are normal has a different job from one given
no labels. Keep the two results separate. For live monitoring, count false
alarms as well as the delay until a real change is noticed.

## Try three forecasts with the current release

This example uses [the Pyra installation](index.md). It creates a small set
of daily sales histories and holds back the final week. Each trial sees only
the earlier days. The final week is scored once, after the choice is fixed.

```python
import numpy as np
from nogpu.pyra import PyraForecast

rng = np.random.default_rng(42)
day = np.arange(140)
sales = 50 + (day % 7 < 5) * 20 + rng.normal(size=(12, len(day)))

def forecasts(past):
    model = PyraForecast().fit(past, horizon=7, season=7)
    return {
        "pyra": model.forecast()["mean"],
        "last day": np.repeat(past[:, -1:], 7, axis=1),
        "last week": past[:, -7:],
    }

errors = {}
for cutoff in (105, 112, 119, 126):
    for name, prediction in forecasts(sales[:, :cutoff]).items():
        truth = sales[:, cutoff:cutoff + 7]
        errors.setdefault(name, []).append(np.abs(truth - prediction).mean())

chosen = min(errors, key=lambda name: np.mean(errors[name]))
prediction = forecasts(sales[:, :133])[chosen]
print(chosen, np.abs(sales[:, 133:] - prediction).mean())
```

A simulation checks the procedure. On real sales data, reconstruct what was
available at each cutoff. A correction received on Tuesday cannot enter
Monday's mean, missing rate, season estimate or model choice. Recompute those
descriptions inside each training window too. Keep a final test period that
you never use to pick a model or tune the selection rule.
