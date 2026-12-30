# PyraForecast: forecast many series at once

Sales per shop, traffic per road, spending per customer: often you need the next few
steps of many series, and an idea of how sure to be. `pn.pyra.forecast` gives every
entity of a panel a mean and an 80% range. You name the horizon and the season.
There is nothing else to tune.

Entities may have different lengths and end on different dates. Each one is forecast
from its own last row on.

A bare `pip install nogpu` can forecast. With `nogpu[pyra]` it uses SciPy for some numerical operations. Tiny rounding differences are possible.

## Try it here

<iframe src="https://nogpu.ai/embed/week" title="Tear off the end of a line and let PyraForecast continue it" loading="lazy" width="100%" height="840" style="border: 0"></iframe>

This is PyraForecast itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/week).
The line comes from a clinic that shuts at the weekend, so there is a rhythm to learn. Where there is none, a
forecast may add little: [on this other line](repair.md#the-end-is-missing) it only ties with repeating the last day.

## Example

Four shops with nine years of monthly sales, and a forecast of the year after.

```python
import numpy as np
import polars as pl
from datetime import date
import nogpu as pn
rng = np.random.default_rng(0)
months = pl.date_range(date(2015, 1, 1), date(2023, 12, 1), "1mo", eager=True)
t = np.arange(len(months))
sales = pl.concat(
    pl.DataFrame({
        "shop": shop,
        "month": months,
        "sales": level + growth * t
        + 0.2 * level * np.sin(2 * np.pi * t / 12)
        + np.cumsum(rng.normal(0, level / 50, len(t))),
    })
    for shop, level, growth in [
        ("Bath", 100, 0.5), ("Cork", 300, 1.0), ("Lyon", 200, -0.4), ("Oslo", 500, 2.0),
    ]
)

forecast = pn.pyra.forecast(sales, horizon=12, column="sales", season=12)
print(forecast.head(3))
```

```text
shape: (3, 6)
┌──────┬─────────┬────────────┬────────────┬────────────┬────────────┐
│ shop ┆ horizon ┆ month      ┆ mean       ┆ lower      ┆ upper      │
│ ---  ┆ ---     ┆ ---        ┆ ---        ┆ ---        ┆ ---        │
│ str  ┆ i64     ┆ date       ┆ f64        ┆ f64        ┆ f64        │
╞══════╪═════════╪════════════╪════════════╪════════════╪════════════╡
│ Bath ┆ 1       ┆ 2024-01-01 ┆ 169.215984 ┆ 166.524583 ┆ 171.790378 │
│ Bath ┆ 2       ┆ 2024-02-01 ┆ 179.245012 ┆ 175.137293 ┆ 183.201518 │
│ Bath ┆ 3       ┆ 2024-03-01 ┆ 187.146181 ┆ 181.873181 ┆ 192.251746 │
└──────┴─────────┴────────────┴────────────┴────────────┴────────────┘
```

You get one row per entity and step:

| Column | Meaning |
|---|---|
| `horizon` | 1 for the next step, 2 for the one after, and so on. |
| your time column | The future time, if your dates have a regular step: fixed, monthly, month end or weekdays. Otherwise it is empty and a warning says so. |
| `mean` | The forecast. |
| `lower`, `upper` | The 10th and 90th percentiles, an 80% range. |

## The range is a little narrow

On the official test reported at [nogpu.ai/d/fc](https://nogpu.ai/d/fc), the 80% range
held the true value 75.7% of the time. Leave some extra room if a miss is expensive.

That test had many series. **For a series on its own the range is far too narrow** (the function warns you), and
for a handful still too narrow: a few practice stretches say little about the errors to
come. Pass related series together, and do not lean on the range of a lone one.

## How it works

1. **Clean view.** Each series is put on a scale where its swings are about even, and
   its seasonal pattern is taken out. A weak pattern is shrunk towards none.
2. **Many simple methods.** Eleven to eighteen classic methods forecast it: smoothing,
   theta, damped trend, ARIMA, ridge regression, repeating the last season, and a level
   times a seasonal shape.
3. **Practice.** Every method also forecasts the last two or three stretches of
   `horizon` steps, using only the data before them.
4. **Average.** Methods that did well in practice get more weight. With little practice
   data the weights stay close to those that suit the whole panel.
5. **Range.** The size and shape of the practice errors give the range.
6. **Guard.** The mean is kept from running away beyond what the history supports.

## Entities learn from each other

This is by design. Three things are shared by the whole panel: the search for a second,
longer cycle, the starting weights, and the growth and shape of the range. So another
entity's past can move a forecast a little. Calling the function once per entity keeps
them apart, but then each range is far too narrow.

It never looks ahead. A forecast uses only the rows you pass, and none dated after the
entity's own last row. If one shop's data ends in March and the others run to June, no
April to June value changes that shop's forecast. *How many* later rows the others have
still can, a little, because practice stretches are counted back from each entity's last
row. In a backtest, cut the panel at each test date and call the function on the rest.

## Settings that matter

| Setting | What to give |
|---|---|
| `horizon` | The number of steps you need. The weights are chosen for it, so do not ask for 24 steps if you use 6. |
| `season` | Steps in one season: 12 for monthly data, 4 for quarterly, 7 for daily data with a weekly pattern, 24 for hourly. `1` means none. A longer cycle that is a multiple of it, such as a week in hourly data, is looked for in the data. |

Some pairs have settings of their own, chosen by backtests on a sample of the training
data of the M4 forecasting competition (for yearly data also of M3 and the tourism one): how much history to read, and a few extra
methods. They apply only when horizon and season both match.

| Data | `horizon` | `season` |
|---|---|---|
| Yearly | 4 or 6 | 1 |
| Quarterly | 8 | 4 |
| Monthly | 18 | 12 |
| Weekly | 13 | 1 (also tries a 52-week cycle) |
| Daily | 14 | 1 (also tries a 7-day cycle) |
| Hourly | 48 | 24 |

## More than a mean and a range

The class takes a list of arrays and keeps the fitted model:

```python
from nogpu.pyra import PyraForecast

shops = [part["sales"].to_numpy() for part in sales.partition_by("shop")]
model = PyraForecast().fit(shops, horizon=12, season=12)

year = model.percentiles(total=True)           # 1st to 99th percentile of the year's sum
paths = model.sample_paths(500, seed=0)        # 500 possible years per shop
parts = model.explain(0)                       # each method's forecast and weight
model.update([[160.0], [350.0], [95.0], []])  # new values, without a new fit
```

`update` moves the state on but keeps every fitted number, so fit again now and then. If the series do not end together, pass `ends=`, the position of each one's last
value on a shared calendar. `pn.pyra.forecast` does this for you.

## When not to use it

- **You know what drives the series.** Prices, promotions and holidays cannot be given.
  Use a model with features instead.
- **Rows are not evenly spaced.** Rows are read as equal steps. A gap is not noticed, so
  fill it first, for example with [`pn.pyra.impute`](impute.md).
- **You have one series and need its range.** See above. The mean is still usable.
- **The history is very short.** Four rows are the minimum. With fewer than ten practice
  errors in the whole panel, the range is that of a random walk.
- **Growth explodes.** The guard flattens a rise far beyond the history's own range.
- **Something was held still and then let go**, such as a currency peg. If the flat part
  still jitters a little, the range can become absurdly wide.

The forecasts were measured at [nogpu.ai/d/fc](https://nogpu.ai/d/fc). Before you rely on
them, compare them with a simple guess, such as last year's value, on your own past data.
[Forecast evaluation](../forecast-evaluation.md) has the tests for that.
