# Group similar things: PyraCluster

`pn.pyra.cluster` puts every entity of a panel into one group, as of a date you choose.
`PyraCluster` is the model behind it, for any numeric table. Both run on one
ordinary CPU and need `pip install 'panelary[pyra]'`.

Use them to find stocks that trade alike, shops with the same rhythm, or customers
with similar numbers, when nobody has labelled the groups for you.

## Try it here

<iframe src="https://nogpu.ai/embed/sort" title="Shuffle six weeks of days and let PyraCluster sort them" loading="lazy" width="100%" height="1060" style="border: 0"></iframe>

This is PyraCluster itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/sort).
On a table this small k-means is enough, and the chart says so.

## A panel: who moves together?

```python
import numpy as np
import polars as pl
import panelary as pn
rng = np.random.default_rng(0)
markets = rng.normal(size=(3, 250))
prices = pl.concat(
    pl.DataFrame({"ticker": f"S{i:02}", "day": range(250)}).with_columns(
        close=100 * np.cumprod(1 + (markets[i % 3] + rng.normal(size=250)) / 100)
    )
    for i in range(30)
)

groups = pn.pyra.cluster(
    prices, columns="close", changes="returns", n_clusters=3,
    at=199, entity="ticker", time="day",
)
print(groups.group_by("cluster").len().sort("cluster"))
```

```text
shape: (3, 2)
┌─────────┬─────┐
│ cluster ┆ len │
│ ---     ┆ --- │
│ i32     ┆ u32 │
╞═════════╪═════╡
│ 0       ┆ 10  │
│ 1       ┆ 10  │
│ 2       ┆ 10  │
└─────────┴─────┘
```

The result has one row per entity: its key and `cluster`. Only rows at or before
`at` are used, and later data never changes the answer.

## How a history becomes one point

There are two ways to compare entities, and they answer different questions.

| `by=` | An entity is | It groups entities that |
| --- | --- | --- |
| `"history"` (default) | all its values up to `at` | move together, whatever their level |
| `"latest"` | its last row up to `at` | look alike on that date |

**`by="history"`** works on the dates of all entities together:

1. Each column of each entity is centred on its own mean. Values more than 1.5
   standard deviations out are pulled in, so one wild day does not decide.
2. Recent dates count more. By default a date a quarter of the way back counts half.
3. Every series is scaled to the same length, so volatile and calm entities are
   treated alike.
4. Two entities are close when they relate in the same way to *all* the others, not
   just to each other.

A missing value adds nothing in either direction. Several columns count equally.

Levels carry no information here, and trends mislead: any two prices that rose look
alike. Pass changes, or set `changes="returns"` for prices or `"difference"` for
rates. A gap is never bridged: a missing price costs the two returns next to it.

**`by="latest"`** hands the last rows to `PyraCluster` as a plain table. The last row
of an entity that stopped reporting is old, so filter those out first.

An entity that cannot be compared gets a null `cluster`: fewer than three values, no
change at all, or a missing value in its last row.

## A table: which rows are alike?

```python
from panelary.pyra import PyraCluster

kind = np.arange(400) % 4
x = 5 * np.eye(4)[kind] + rng.normal(size=(400, 4))
x = x * [1, 10, 1_000, 100_000]                 # four columns in different units

model = PyraCluster(4).fit(x[:300])
print(np.bincount(model.labels_))               # about 75 rows in each group
print(model.predict(x[300:308]))                # the four kinds, in turn
```

`predict` places new rows with the fit as it stands. It does not change the fit, and
no new row influences another. Fit on the training rows, then predict the rest.

How it works:

1. If the columns are in very different units, each is divided by its standard
   deviation. Wide tables are reduced to 50 principal components.
2. Every row is linked to its 15 nearest rows. Close neighbours get strong links.
3. The network is shrunk by joining nodes with their nearest neighbours, until at
   most about a thousand are left.
4. Those are merged into the groups you asked for. Two ways of merging vote.
5. The groups are handed back down, and rows that fit better elsewhere move.

Above 20,000 rows the neighbour search takes a shortcut and can miss a few.

The default setting is the one measured at
[nogpu.ai/d/clu](https://nogpu.ai/d/clu), where the model was given a table and the
number of groups. `by="history"` is a different method and was not part of that
comparison.

## Settings that matter

- **`n_clusters`**: give it when you know it. Without it the model estimates a number
  and says in `group_rule_` where it came from. For tables it stops merging when
  that no longer pays. For histories it takes about the square root of half the
  number of entities, unless the data shows a clear number. Treat an estimate as a
  starting point: it need not match the categories you have in mind.
- **`half_life`** (histories): how many dates back count half. Shorter follows change
  faster and is noisier. `math.inf` makes all dates count the same.
- **`preset`** (tables): `"balanced"` is the default. `"fast"` uses 10 links per row,
  `"broad"` 30, and both merge in one way only. Try them for long, thin shapes, such
  as a ring around a blob, which the default sometimes cuts in two.
- **`max_clusters`**: the most groups an estimate may return, 32 by default.

## Groups through time

Call it once per date, and use each result from that date on:

```python
history = pl.concat(
    pn.pyra.cluster(
        prices, columns="close", changes="returns", n_clusters=3,
        at=day, entity="ticker", time="day",
    ).with_columns(day=pl.lit(day))
    for day in (99, 149, 199, 249)
)
```

Joining today's groups onto earlier rows is lookahead: they were made with data that
did not exist then. Group numbers are names, not ranks, and group 2 in one month need
not be group 2 in the next.

## When not to use it

- **Groups of very different sizes.** The merging favours groups of similar size. It
  can split a dominant group and absorb a tiny one. To find a few odd rows, use a
  detector.
- **Compact, round groups in a small table.** k-means is simpler, and can do better
  there.
- **When every row must belong somewhere sensible.** Each row gets a group, also when
  it fits none. There is no "noise" label.
- **Text, categories or missing values in a table.** Encode and fill them first.
- **Shapes that are shifted in time.** `by="history"` compares the same dates. For the
  same pattern at different moments use `pn.cluster(method="kshape")`.
