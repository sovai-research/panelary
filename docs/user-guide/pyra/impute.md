# PyraImpute: fill gaps from the past only

Sensors drop out, feeds stall, a field is not reported for a day. `pn.pyra.impute`
fills such gaps in a panel with several related columns. It looks at what the
other columns say in the same row, at how the column has lately differed from
them, and at its daily and weekly pattern.

It is **point in time**: a fill never uses a later row, and it never changes when
later rows arrive. So you can use the filled columns as features in a backtest.

It needs nothing beyond `pip install panelary`.

## Try it here

<iframe src="https://nogpu.ai/embed/fill" title="Rub out part of a line and let PyraImpute fill it" loading="lazy" width="100%" height="820" style="border: 0"></iframe>

This is PyraImpute itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/fill).
A gap is one of [seven kinds of damage](repair.md) you can repair like this.

## Example

Two weather stations, four related hourly readings each, for 40 days. Each reading
is missing for 12 hours now and then.

```python
import numpy as np
import polars as pl
import panelary as pn
rng = np.random.default_rng(0)
hours = np.arange(960)
frames = []
for station in ("north", "south"):
    weather = np.zeros(960)
    for t in hours[1:]:
        weather[t] = 0.95 * weather[t - 1] + rng.normal()
    readings = {
        name: level + weight * weather + 2 * np.sin(2 * np.pi * hours / 24)
        + 0.3 * rng.normal(size=960)
        for name, level, weight in [
            ("street", 15, 1.0), ("roof", 14, 0.8), ("park", 13, 1.2), ("river", 9, 0.5),
        ]
    }
    frames.append(pl.DataFrame({"station": station, "hour": hours, **readings}))
truth = pl.concat(frames)

names = ["street", "roof", "park", "river"]
gappy = truth.with_columns(
    pl.when((pl.col("hour") + 20 * i) % 90 >= 12).then(pl.col(name)).alias(name)
    for i, name in enumerate(names)
)

filled = pn.pyra.impute(gappy, entity="station", time="hour", warmup=300)

carried = gappy.with_columns(pl.col(names).forward_fill().over("station"))
gap = gappy["street"].is_null() & (gappy["hour"] >= 300)
for label, guess in [("last reading", carried), ("pn.pyra.impute", filled)]:
    error = (guess["street"] - truth["street"]).filter(gap)
    print(f"{label}: off by {error.abs().mean():.2f} degrees on average")
```

```text
last reading: off by 2.22 degrees on average
pn.pyra.impute: off by 0.33 degrees on average
```

The gaps in the first 300 hours of each station are still there. That is on purpose.

## The warm-up

The model learns from the first `warmup` rows of each entity and fills the rows
after them. **Gaps inside the warm-up stay empty.** The model was fitted on all of
those rows, so filling an early one would use later ones.

- The default is 200 rows, or 500 for `preset="balanced"`.
- `warmup` is a number of rows, never a share. A share of the series would move
  each time a row is added, and every fill would move with it.
- For hourly data with a weekly pattern, use at least 840 rows. A cycle is only
  looked for if the warm-up holds about four of them.
- An entity with no rows after the warm-up comes back as it is, with a warning. So
  does a column with fewer than 20 readings, or only one value, in the warm-up.

Drop the warm-up rows before you train on the result, or fill them with a simple
rule that also looks back only, such as `pn.impute(filled, method="ffill")`.

## How it works

1. Each column is scaled by its mean and spread in the warm-up, so units do not
   matter. A daily or weekly pattern is taken out if it helps to predict the end of
   the warm-up.
2. The columns are treated as jointly normal. A missing cell gets its expected value
   given the cells of its row that are there. A reading far from what the others
   imply is kept, but not used as evidence.
3. A small Kalman filter per column follows how far the column has lately been from
   that expectation, and carries this into the gap, fading as the gap gets older.
4. After the warm-up the means, the relations and the pattern keep adapting. Each
   update uses finished rows only.

`preset="balanced"` adds two other guesses, a joint filter over all columns and the
last reading, plus a correction learned on gaps it makes itself in the warm-up. It
mixes them by the age of the gap.

## Settings that matter

| Setting | Use it when |
|---|---|
| `warmup` | You need fills earlier (fewer rows) or have a long history (more rows, better start). At least 30, or 300 for `"balanced"`. |
| `preset="balanced"` | Whole rows go missing at once, or columns wander without returning to a mean. It does more work. |
| `season=(5, 21)` | Your rows are not hourly. Cycle lengths are counted in rows; the default is `(24, 168)`. `None` looks for no cycle. |
| `columns=` | Only some columns belong together. Columns serve as evidence for each other. |

Both presets were measured at [nogpu.ai](https://nogpu.ai/d/imp), where they scored
about the same.

## Let entities help each other

`pn.pyra.impute` never mixes entities. If your entities do move together, make the
panel wide, one column per entity and reading, and use the class:

```python
from panelary.pyra import PyraImpute

wide = gappy.pivot(on="station", index="hour", values=names)
matrix = wide.drop("hour").cast(pl.Float64).to_numpy()

model = PyraImpute().fit(matrix[:300])
rows = model.readout(matrix[300:])
```

`fit` learns from the warm-up and `readout` fills the rows that follow. For a live
feed, keep the rows since the warm-up and call `readout` on all of them when new ones
arrive. The earlier fills come back the same.

## When not to use it

- **Prices and other random walks.** The last reading is hard to beat there. Use
  `pn.impute(method="ffill")`, or fill returns instead of prices.
- **Unrelated columns.** With nothing to learn from its neighbours, a gap is filled
  with little more than the column's own recent level.
- **When you want the best guess with hindsight.** A method that also reads the rows
  after a gap has more to go on. Do not use one for a backtest.
- **Uneven rows.** Rows are taken to be one step apart. If hours are absent
  altogether, add them as empty rows first.
- **Bad values such as -9999 or a misplaced decimal point.** Set them to null first. One
  huge reading also disturbs later fills, most of all with `"balanced"`.
- **Categories, flags and counts near zero.** Fills are real numbers, and they can be
  negative.
