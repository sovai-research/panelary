# Find where a recording changes: PyraChange

You have a finished recording: a day of sensor readings, a year of returns, a
patient's night. Somewhere in it, things changed. PyraChange finds the rows where
a new stretch begins, says how clear each change is, and recognises a state that
comes back. You do not say how many changes to expect, and there is nothing to tune.

!!! warning "Not point in time"
    PyraChange reads the whole history before it places a single change. New rows
    can move, add or remove changes it reported earlier. Use it to study the past.
    Never turn its answer into a feature, a trading signal or an alert. To watch
    data as it arrives, use `pn.pyra.monitor`.

## Try it here

<iframe src="https://nogpu.ai/embed/move" title="Move part of a line and let PyraChange find where it began" loading="lazy" width="100%" height="800" style="border: 0"></iframe>

This is PyraChange itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/move).
PyraImpute then puts the line back: [how that works](repair.md#the-rest-has-moved).

## Example

```python
import numpy as np
import polars as pl
import panelary as pn
rng = np.random.default_rng(0)
df = pl.DataFrame({
    "machine": ["A"] * 1000 + ["B"] * 1000,
    "minute": list(range(1000)) * 2,
    "heat": rng.normal(size=2000),
    "load": rng.normal(size=2000),
})
# Machine A runs hot from minute 600 on. Machine B never changes.
hot = (pl.col("machine") == "A") & (pl.col("minute") >= 600)
df = df.with_columns(pl.col("heat") + 5 * hot)

print(pn.pyra.change(df, entity="machine", time="minute"))
```

You get one row per change: the entity, the time of the first row of the new
stretch, and a `strength`. Machine B has no row, because nothing changed there.
Every entity is split on its own, with all its columns read together.

For the states as well, use the class on one entity at a time:

```python
from panelary.pyra import PyraChange

x = rng.normal(size=(3000, 3))
x[1000:2000] += 4                 # a level that comes, and goes again
model = PyraChange().fit(x)
print(model.changes_)             # [1000 2000]
print(model.states_[[0, 1500, 2500]])  # [0 1 0]: the first state is back
print(model.explain()[0])
```

## How it works

It cuts the recording into short blocks and describes each one. Then it looks for
the boundaries that make the blocks between them most alike, with a charge for
every extra boundary so that noise does not get its own segment. At the end it
moves each boundary to the exact row of a clear jump.

What it compares depends on the recording:

| Recording | What it compares |
| --- | --- |
| Several columns that keep moving | Level, movement and spread of each column |
| Several columns that hold still, then jump | The jumps, most of all those that columns share |
| One column that keeps moving, 512 to 32,768 rows | Its rhythm: short Fourier spectra |
| One column that holds still, or one of another length | The jumps, or the spectra left and right of each row |

`model.params_["mode"]` tells you which one it used.

## Settings that matter

- **`columns`**: the most important choice. Columns are read together and their
  evidence is averaged, so pass the ones that should show the change. A jump in one
  of twenty moving columns goes unseen.
- **`dependence=True`**: also look for columns whose own behaviour stays the same
  while the link between them flips from strongly positive to strongly negative.
  Off by default, and not part of the published test.

## When not to use it

- **For anything live.** See the warning above.
- **For a shift in level of one noisy column.** With a single moving column it
  compares rhythm and shape, and can miss a jump in level however large. Give it a
  second column, and it sees level and spread as well:

    ```python
    x = np.random.default_rng(3).normal(size=2000)
    x[1000:] += 5
    print(PyraChange().fit(x).changes_)                               # []
    print(PyraChange().fit(np.column_stack((x, np.abs(x)))).changes_)  # [1000]
    ```

- **For a short, noisy single column.** Below about 2,000 rows, it often reports
  changes that are not there.
- **For prices and other series that wander.** They have no stable level to
  return to, so it cuts them into pieces. Use returns or changes instead.
- **When rows are unevenly spaced.** It counts rows, not hours. Resample first.
- **As a test.** `strength` is not a probability, and you can compare it only
  within one entity.

It needs at least 16 rows per entity and no missing values. Fill gaps first, for
example with `pn.pyra.impute`.

## How good is it

It was measured at [nogpu.ai](https://nogpu.ai/d/cpd) on public recordings, next
to other methods, and the defaults here are the settings used there. Two things to
know when you read that page. Those recordings had been looked at while the model
was built, so its score may fall on new data, and on two other sets an earlier
version scored well below the best published method. The run
times there are those of this NumPy version, on one thread of a laptop.
