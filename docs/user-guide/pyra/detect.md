# Spot odd readings: `pn.pyra.detect`

`pn.pyra.detect` gives every reading of a recording a score: the higher, the odder.
Use it to look back over data you already have, such as a month of sensor logs,
and find the stretches worth a person's time.

It reads the whole recording, so it is for looking back only. To decide while
rows are still coming in, use [`pn.pyra.monitor`](monitor.md).

```bash
pip install 'panelary[pyra]'
```

## Try it here

<iframe src="https://nogpu.ai/embed/odd" title="Change a line and let PyraDetect look for odd readings" loading="lazy" width="100%" height="780" style="border: 0"></iframe>

This is PyraDetect itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/odd).
PyraImpute then puts the reading back: [how that works](repair.md#one-reading-is-wrong).

## An example

Two pumps, one reading an hour, with a daily cycle. Pump B runs flat for 12 hours.

```python
import numpy as np
import polars as pl
import panelary as pn
rng = np.random.default_rng(0)
hour = np.arange(1000)
flow = np.sin(2 * np.pi * hour / 24) + rng.normal(0, 0.1, (2, 1000))
flow[1, 700:712] = 0.0

df = pl.DataFrame({
    "pump": ["A"] * 1000 + ["B"] * 1000,
    "hour": np.tile(hour, 2),
    "flow": flow.ravel(),
})

# The first 400 hours of each pump are known to be normal.
out = pn.pyra.detect(df, normal=400, entity="pump", time="hour")

top = out.sort("anomaly_score", descending=True).head(12)
print(top["pump"].unique().to_list(), top["hour"].min(), top["hour"].max())
```

```text
['B'] 698 709
```

No reading in that stretch is unusual on its own: the flow passes through zero
twice a day. It is odd because of where in the cycle it happens and because the
pump stops moving, and that is what the model looks at.

The model looks at windows, so the top rows can start a little before the event or
end a little after it.

You get the same rows back, sorted by pump and hour, with one new column,
`anomaly_score`.

## Tell it what is normal

This is the setting that matters most. With `normal`, the model learns from a
stretch you trust and marks what strays from it. Without it, each entity is
compared with itself. That still finds rare events, but it scores much lower
(measured at [nogpu.ai](https://nogpu.ai/d/ad), both ways).

- `normal=400` is the first 400 rows of each entity. At least 40, and more is
  better: take several full cycles.
- `normal=date(2024, 3, 31)` is every row up to and including that date.
- If the normal stretch itself holds a fault, the model learns that the fault is
  normal.

`columns` picks the columns to look at. With several, each is scored alone and
the oddest one sets the score of the row. A reading that is only odd because two
columns disagree with each other is not seen.

## Read a score

A score ranks the rows of one entity. It is not a probability, it can be
negative, and there is no built-in limit. Two good ways to use it:

- **Look at the top.** Sort, and check as many as you have time for.
- **Set a limit from the past.** Take the scores of a stretch that you have
  checked, and use a value it rarely reached.

The class shows where a score comes from:

```python
from panelary.pyra import PyraDetect

pump = df.filter(pl.col("pump") == "B")["flow"].to_numpy()
model = PyraDetect().fit(pump[:400])
scores = model.score_offline(pump)
why = model.explain(705)
print({k: round(v, 1) for k, v in why.items() if k in ("width", "novelty", "cycle")})
```

```text
{'width': 8, 'novelty': 3.3, 'cycle': 8.6}
```

The parts add up to the score. `novelty` is the distance from normal windows,
`cycle` is a broken cycle, `impulse` is a single spike, `persistence` is a longer
event, and `background` is the score the reading would get without a normal
stretch. `width` is the window, in rows, in which it stood out most.

## How it works

1. It cuts the normal stretch into windows of several widths, among them the
   length of the cycle it finds.
2. It sums up each window in a few numbers: level, spread, range, and how much
   the readings move. It keeps a small set of normal windows per width.
3. It does the same for the whole recording. A window far from every normal
   window is odd.
4. It adds evidence that windows blur: single spikes that their neighbours do not
   explain, and departures from the normal cycle.

## When not to use it

- **A simple limit is enough.** If a value above 90 degrees is a fault, write
  `pl.col("temp") > 90`. If the series has no trend and no cycle and you only
  care about big spikes, the distance from the median does the job, and anyone
  can check it:

    ```python
    middle = pl.col("flow").median().over("pump")
    spread = (pl.col("flow") - middle).abs().median().over("pump") * 1.4826
    spikes = df.filter((pl.col("flow") - middle).abs() > 6 * spread)
    ```

    Use `pn.pyra.detect` when odd depends on what came before: a cycle, a change in
    how the signal moves, a stretch that is too quiet.

- **You need an answer now.** Later rows change earlier scores. Never use
  `anomaly_score` as a feature in a forecast or a backtest: it has seen the
  future.
- **The behaviour drifts.** If normal in June is not normal in December, a June
  sample marks all of December. Score shorter periods with their own sample.
- **There are gaps.** Fill them first, for example with `pn.pyra.impute`. The model
  stops with an error on missing values, and does not guess.
- **There are fewer than 40 rows per entity.** Those entities get null and a
  warning.
