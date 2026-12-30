# Map complex data (PyraMap)

`PyraMap` turns a wide table into a picture. Each row becomes one point in two
dimensions, and rows that are alike end up close together. Use it to see which
firms, sensors or customers behave alike, to spot groups and odd ones out, or to
check a clustering by eye.

It is a fast relative of t-SNE and UMAP that runs on one ordinary CPU with NumPy
and SciPy. How it compares with other methods is measured at
[nogpu.ai](https://nogpu.ai/d/dr).

```bash
pip install 'panelary[pyra]'
```

## Try it here

<iframe src="https://nogpu.ai/embed/map" title="Scatter two weeks of hours and let PyraMap put them in order" loading="lazy" width="100%" height="1000" style="border: 0"></iframe>

This is PyraMap itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/map).

## Map the entities of a panel

`pn.pyra.map` draws one point per entity, from the entity's last row at or before a
date.

```python
import numpy as np
import polars as pl
import panelary as pn
rng = np.random.default_rng(0)
kind = np.repeat(rng.integers(0, 3, 60), 4)          # three hidden kinds of firm
panel = pl.DataFrame({
    "firm": np.repeat(np.arange(60), 4),
    "year": np.tile(np.arange(2020, 2024), 60),
    "growth": kind + rng.normal(size=240) / 5,
    "margin": (kind == 1) * 50 + rng.normal(size=240),
    "debt": (kind == 2) * 900 + rng.normal(size=240) * 20,
})

xy = pn.pyra.map(panel, at=2022, entity="firm", time="year")
print(xy.columns, xy.height)
```

```text
['firm', 'year', 'map_0', 'map_1'] 60
```

Plot `map_0` against `map_1` with any chart library and colour the points by
something you did not put in the map. The `year` column says how old each
entity's row is.

Rows after `at` are never read. Without `at`, each entity's last row is used.
Every column gets the same spread first, so a column in dollars does not drown
out a ratio. Pass `scale=False` when your columns already share one unit.

## Map every row of a table

Use the class on a matrix. It takes the columns as they are, so bring them to one
scale first if their units differ.

```python
from panelary.pyra import PyraMap

centre = rng.normal(size=(4, 30)) * 5
x = centre[rng.integers(0, 4, 2000)] + rng.normal(size=(2000, 30))

model = PyraMap().fit(x[:1500])
print(model.embedding_.shape)            # the map: one row per fitted row
print(model.transform(x[1500:]).shape)   # new rows, placed on the same map
```

```text
(1500, 2)
(500, 2)
```

`transform` never moves the fitted points, and each new row is placed by itself:
alone or in a batch, it lands on the same spot. It needs a map of at least 20 rows.

**To follow entities over time**, fit once on a past date and place every later
date with `transform`. Two separate calls to `pn.pyra.map` give two separate maps,
and their coordinates cannot be compared.

## How it works

1. Reduce the columns to at most 50 principal components.
2. Find each row's 15 nearest neighbours.
3. Merge nearest neighbours into groups, and groups into larger groups, until
   at most 1,024 are left. That is the pyramid.
4. Lay out the few top groups so that their distances on the map match those in
   the data.
5. Go back down, level by level. Every group splits into its members, which then
   take a few dozen small steps: neighbours pull, everything else pushes.

The large picture is settled on a few hundred points, so only a few steps are
needed on the full data. Up to 1,024 rows there is no pyramid: they are laid out
in one pass. The measurements at nogpu.ai cover larger sets only; the one-pass
layout was checked on synthetic data.

## Settings that matter

| Setting | Default | When to change it |
|---|---|---|
| `preset` | `"fast-s"` | The measured default. `"balanced"` searches harder for neighbours and uses 90 graded neighbours at the last step. It does more work. |
| `n_neighbors` | `15` | Raise it for a smoother map with less fine detail. It is capped at a third of the rows. |
| `random_state` | `0` | Draw the map with two or three seeds. Trust only what stays. |
| `scale` (`pn.pyra.map` only) | `True` | `False` when the columns share one unit and wide columns should count for more. |

## Reading the map

- Close points are alike. Far points are different, but *how* far is only a rough
  guide.
- The axes have no name and no unit. A mirrored map is the same map.
- The size of a group and the empty space between groups say little.

## When not to use it

- **As input to a model or a test.** Two numbers lose most of the data. Use
  principal components, or the original columns.
- **To prove that groups exist.** Maps of this kind can show clumps in pure noise.
  Use `PyraCluster` or a test, and the map to look
  at the result.
- **With fewer than about 20 entities, or two or three columns.** A table or a
  scatter plot says more.
- **With missing values.** They raise an error. Fill them first.
- **When a picture must never change.** On one machine the same data, settings and
  seed repeat exactly. Another processor, NumPy build or number of threads can
  round the last digit differently, and that can mirror the map or shift groups.
  Store the coordinates.

## No lookahead

`pn.pyra.map(..., at=date)` is point in time: later rows are never read. With the
class, *you* choose the rows. `fit` reads all of them, so fit on the rows known at
the time and use `transform` for later ones. See
[Leakage & correctness](../../leakage.md).

## Based on

t-SNE (van der Maaten and Hinton, 2008), first-neighbour merging from FINCH
(Sarfraz, Sharma and Stiefelhagen, 2019), repulsion on a grid (Linderman et al.,
2019), heavy-tailed kernels (Kobak et al., 2019) and the density term of densMAP
(Narayan, Berger and Cho, 2021).
