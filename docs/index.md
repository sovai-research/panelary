# NoGPU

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
width on later observations. The [CPU options](cpu-options.md)
include calibration from released errors, past-only gap filling, versioned
event summaries, frozen lag models and text features.

## Automatic or pinned

`ng.forecast` uses the default in the installed release. `ng.forecast_a`
keeps the first generation. The same choice is available for every model.
The library recognises the structure of the data now. Switching models based
on that structure needs independent evidence that the switch helps. We
keep the default fixed until we have it.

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
Automatic and pinned calls use the same dependencies. Calls run locally.

[Compare three approaches per task](user-guide/pyra/choosing.md) ·
[See how inputs are recognised](automatic.md) · [Use the panel API](panels.md)

For existing Panelary code, install NoGPU and change `import panelary as pn`
to `import nogpu as pn`. Both distributions can be installed independently.
The [migration guide](https://github.com/sovai-research/nogpu/blob/main/MIGRATING.md)
covers module imports and configuration.
