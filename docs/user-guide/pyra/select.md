# Choose useful columns: PyraSelect

You have a hundred columns and something to predict. PyraSelect ranks the columns
by how much they help and hands you the best few. It is made for speed: use it to
cut a wide table down before a slower model, or when you must choose again in every
fold.

!!! warning "It learns from the target: run it inside the fold"
    PyraSelect is fit on exactly the rows you pass in, and it reads their target.
    Pass training rows only, and choose again in every fold. If you choose once on
    the whole table, the test rows have helped to pick the columns, and your score
    is too good to be true.

## Try it here

<iframe src="https://nogpu.ai/embed/dig" title="Bury three sensors in junk and let PyraSelect dig them out" loading="lazy" width="100%" height="1250" style="border: 0"></iframe>

This is PyraSelect itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/dig).
Set the link to "Straight" to see when you do not need it: plain correlation then finds the same sensors.

## Example

```python
import numpy as np
import polars as pl
import panelary as pn
x = np.random.default_rng(0).normal(size=(600, 4))
df = pl.DataFrame(x, schema=["size", "value", "speed", "noise"]).with_columns(
    stock=pl.Series(["A"] * 300 + ["B"] * 300),
    day=pl.Series(list(range(300)) * 2),
    up=pl.col("value") - pl.col("speed").abs() > -0.5,
)
train = df.filter(pl.col("day") < 200)

print(pn.pyra.select(train, target="up", k=2, entity="stock", time="day"))
# ['value', 'speed']
```

`speed` has no straight-line link with `up`, since both high and low speeds count
against it. PyraSelect finds it all the same.

You get a list of names, best first, like `pn.select`. With cross-validation:

```python
from panelary import PanelFrame, PurgedKFold

panel = PanelFrame(df, entity="stock", time="day")
for train, test in PurgedKFold(n_splits=4, horizon=1, embargo=1).split(panel):
    chosen = pn.pyra.select(train, target="up", k=2)
    print(chosen)  # fit your model on train[chosen], score it on test[chosen]
```

On arrays, use the class: `PyraSelect(k=2).fit(x, y).transform(x_new)`.

## How it works

1. **Each column alone.** It measures how much of the target a straight line
   explains, and how much 16 bins explain. Bins catch bends, steps and U shapes.
2. **One by one.** It takes the best column, then lowers the score of every column
   that says the same thing, and repeats. A copy of a chosen column drops back.
3. **Pairs, if nothing stands out.** When no column looks useful alone, it checks
   which pairs matter through the sign of their product.

With many rows it reads a random sample: 1,536 rows for classes, 4,096 for numbers.
The seed is fixed, so the same table gives the same answer.

## Settings that matter

- **`k`**: how many columns you want. It does not pick this number for you.
- **`columns`**: the candidates. By default that is every numeric column but the
  keys and the target. If the panel holds other columns from the future, such as a
  second label, name the candidates yourself.
- **`classification`**: text and true/false targets are classes, decimal targets
  are numbers. For whole numbers you have to say, because 0 and 1 can be either.
- **`class_weight="balanced"`**: when a rare class matters as much as a common one.
- **`interaction_order=2`** or **`3`**: search harder for one group of columns that
  only works together.
- **`screen_size=512`**: for thousands of columns and a target with classes. It
  keeps the 512 columns whose class means differ most, and ranks those.

Rows without a target are left out. Missing cells count as the column's median
while ranking, and constant columns are never chosen.

## When not to use it

- **When you want the best columns and can wait.** In the
  [test at nogpu.ai](https://nogpu.ai/d/fs), CatBoost importance picked better
  columns on eight of the ten tables. It also takes far longer. If you choose once
  and train for hours, use CatBoost.
- **To decide what causes what.** It finds columns that predict.
- **To test whether a column matters at all.** It always fills the list, with
  noise if there is nothing better. Check the choice on rows it has not seen, for
  example with `panelary.select.mda`.
- **When each entity has its own level.** All entities are ranked together. Bring
  the columns to one scale per entity first, or the ranking sees who a row belongs
  to and not what happened.

## How good is it

The [test at nogpu.ai](https://nogpu.ai/d/fs) covers ten public tables with classes,
which had been used while the model was built. Numeric targets were not part of it.
For classes, the defaults here are the settings used there. The run times on that
page are those of this NumPy version, on one thread of a laptop.
