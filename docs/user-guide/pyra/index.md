# Pyra: fast models for one CPU

Start with [automatic calls](../../automatic.md) or [compare generations](choosing.md). The underlying `pn.pyra` namespace holds nine models for the everyday jobs of time series and tables. Each one
runs on an ordinary CPU, needs no GPU, and has one default setting that is meant to work
as it is.

```bash
pip install "nogpu[pyra]"
```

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

The gaps in the first 200 hours stay empty: the model learns from those rows, and filling
them would use what came later.

## Which one do I need?

| Your job | Use | Can it see the future? |
| --- | --- | --- |
| [Fill gaps](impute.md) | `pn.pyra.impute` | No. It fills from the past only. |
| [Group similar things](cluster.md) | `pn.pyra.cluster` | No, if you say `at=` which date. |
| [Map complex data](map.md) | `pn.pyra.map` | No, if you say `at=` which date. |
| [Forecast many series](forecast.md) | `pn.pyra.forecast` | No. It starts after each entity's last row. |
| [Spot odd readings](detect.md) | `pn.pyra.detect` | **Yes.** It scores a finished recording. |
| [Watch a live stream](monitor.md) | `pn.pyra.monitor` | No. It reads one row at a time. |
| [Find where things changed](change.md) | `pn.pyra.change` | **Yes.** It reads the whole history. |
| [Choose useful columns](select.md) | `pn.pyra.select` | It learns from the target. Run it inside each fold. |
| [Predict from a table or a panel](boost.md) | `pn.pyra.PyraBoost` | No, if you say when each outcome was known. |

The last column matters if you test ideas on old data. A model that sees the future is
fine for studying the past. It is wrong as an input to a forecast or a backtest.

Every function takes a panel, a table with one row per entity and time, and works on each
entity on its own unless its guide says otherwise. Behind each function is a class, such
as `pn.pyra.PyraImpute`, for plain arrays and for keeping a fitted model.

`pn.impute(df, method="pyra")` and `pn.select(df, method="pyra", target=...)` reach two of
them by the shorter road.

`PyraBoost` also needs CatBoost: `pip install "nogpu[pyraboost]"`.

## Something is wrong with a sensor

[Repair a broken line, seven ways](repair.md) puts five of these models together: a missing
piece, a wrong reading, a sensor that sticks, shakes or was moved, tops that are cut off, and
an end that never came. You can break the line yourself, in your browser.

## What does it cost?

Put a run inside `with pn.receipt():`. It prints what the processor time costs, with a line
for each model, and how quickly a rented GPU would have to finish to cost the same. See
[What did that cost?](../receipt.md)

## How good are they?

[Compare three choices for each task](choosing.md) and try a forecasting contest
that saves the final week for testing.

They were developed at [NoGPU](https://nogpu.ai), which we also run. It measures them
beside the best published methods for CPUs and GPUs, and shows where they lose.

[![Drawing from nogpu.ai: for each task, how much cheaper and how much better or worse the best CPU method is than the best GPU method](https://nogpu.ai/cards/every-task.png)](https://nogpu.ai/#every-task)

The drawing comes from [nogpu.ai](https://nogpu.ai/#every-task). The runs behind it are previews
from one laptop, and GPU bills that were estimated rather than run are marked.

| Job | Results |
| --- | --- |
| Fill gaps | [nogpu.ai/d/imp](https://nogpu.ai/d/imp) |
| Group similar things | [nogpu.ai/d/clu](https://nogpu.ai/d/clu) |
| Map complex data | [nogpu.ai/d/dr](https://nogpu.ai/d/dr) |
| Forecast | [nogpu.ai/d/fc](https://nogpu.ai/d/fc) |
| Spot odd readings | [nogpu.ai/d/ad](https://nogpu.ai/d/ad) |
| Find changes, watch a stream | [nogpu.ai/d/cpd](https://nogpu.ai/d/cpd) |
| Choose columns | [nogpu.ai/d/fs](https://nogpu.ai/d/fs) |
| Predict from a table | Not published yet. We make no claim about it. |

Those results come from public test data, some of which had been used while a model was
being built, and from runs on one laptop. Your data are different. Each guide has a
section on when *not* to use the model: read that first, and compare with the simple
method you use today.
