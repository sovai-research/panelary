# Predict from a table or a panel

`PyraBoost` predicts a number or a class. Give it a plain table, or a panel in
which each outcome arrives some time after the decision. It learns a simple
starting estimate, trains [CatBoost](https://catboost.ai) on what that estimate
missed, and on a panel can also use each entity's own past outcomes.

```bash
pip install 'nogpu[pyraboost]'
```

This adds CatBoost, SciPy and pandas. They load when you first fit a model, not
when you import NoGPU.

## When to try it

- You have a table and want one more model to try beside the ones you already use.
- You forecast something for many shops, products or stocks, and the true value
  is known only days or weeks later. You want the training data cut off at the
  right moment without writing that logic yourself.

We publish no accuracy results for PyraBoost. Treat it as a candidate. Compare it
with plain CatBoost and with the last known value on your own past decisions, as
[shown below](#compare-it-on-your-own-decisions), and keep the simplest one that
does the job.

## A table

```python
import numpy as np
from nogpu.pyra import PyraBoost

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 3))
y = 2 * X[:, 0] + abs(X[:, 1]) + rng.normal(scale=0.1, size=300)

model = PyraBoost().fit(X[:250], y[:250])
model.predict(X[250:])
```

`X` can be a NumPy array, a pandas frame or a polars frame. Text, booleans and
categories are used as categories, and so are dates: turn a date into numbers,
such as the month, before you pass it as a feature. Missing features are fine. A
missing target is an error.

Text, booleans and a small set of whole numbers in `y` are read as classes. Then
`predict` returns the class and `predict_proba` one probability per class, in the
order of `model.classes_`. If your target is a count or a rating, say
`PyraBoost(task="regression")`.

## A panel

```python
import numpy as np
import polars as pl
import nogpu as pn
from nogpu.pyra import PyraBoost

rng = np.random.default_rng(0)
shop, day = np.repeat(np.arange(8), 120), np.tile(np.arange(120), 8)
sales = pl.DataFrame({
    "shop": shop,
    "day": day,
    "weekday": day % 7,
    "orders": 50 + 5 * shop + 8 * (day % 7 > 4) + rng.normal(scale=3, size=len(day)),
}).with_columns(
    # The target: orders three days ahead, known three days after the decision.
    target=pl.col("orders").shift(-3).over("shop"),
    known=pl.col("day") + 3,
)

panel = pn.as_panel(sales, entity="shop", time="day")
model = PyraBoost().fit(
    panel,
    features=["orders", "weekday"],
    target="target",
    known_at="known",
    as_of=100,
)
today = sales.filter(pl.col("day") == 100)
model.predict(today)
```

A `PanelFrame` brings its own keys. For a polars or pandas frame, add
`entity="shop"` and `time="day"`. Predictions come back in the order of the rows
you pass.

Three arguments keep the fit honest:

| Argument | What it says |
| --- | --- |
| `known_at` | The column with the moment each outcome became known. It must be later than the decision. |
| `as_of` | The cutoff. The fit uses rows decided before it whose outcome was known by it. |
| `available_at` | Optional. The column with the latest release date of the features in a row. A row that was not ready in time is an error. |

You can leave later rows and pending outcomes in the data. They are dropped before
anything is computed, so they cannot change a prediction. The model also refuses to
predict a row from before its cutoff. To take in new outcomes, fit again with a
later `as_of`.

PyraBoost cannot tell whether `known_at` is true, or whether a feature was revised
afterwards. Use the values as they stood on the day. See
[Leakage & correctness](../../leakage.md).

## Two-day forecasts with prices or promotions

Use this option when several shops or products have daily observations
and a common weekly pattern. A *driver* is an input like price that may
help explain a change in orders. The example uses only prices already
observed. The forecast at day 79 is for day 81.

```python
from nogpu import ng
import numpy as np
import polars as pl

rng = np.random.default_rng(7)
day = np.tile(np.arange(80), 3)
shop = np.repeat([1, 2, 3], 80)
price = rng.integers(4, 10, len(day))
orders = 50 + shop + day % 7 - 2 * price + rng.normal(size=len(day))
df = pl.DataFrame(dict(shop=shop, day=day, price=price, orders=orders))
sales = pl.col("orders")
df = df.with_columns(
    previous=sales.shift(1).over("shop"),
    weekly=sales.shift(5).over("shop"),
    average=sales.rolling_mean(7).over("shop"),
    earlier=pl.col("price").shift(2).over("shop"),
    target=sales.shift(-2).over("shop"),
    known=pl.col("day") + 2,
).filter(pl.col("day") >= 6)

result = ng.predict(
    df, target="target", entity="shop", time="day",
    known_at="known", as_of=79, model_task="regression",
    columns=["orders", "previous", "weekly", "average", "earlier", "price"],
    stabilize="drivers", driver_pairs={"earlier": "price"},
)
print(result)
```

The model checks that the later reading on an earlier row equals the
earlier reading two days later. You can omit `driver_pairs` when this
relationship is unambiguous. For a planned promotion, use today's flag
and the flag for the forecast date **as scheduled today**. A revised
calendar or a future sale price can leak information. Supply
`available_at` to check the recorded release dates.

The weekly reading is five days old because the target is two days
ahead. The seven-day mean includes today. Compute both within each
shop. Training needs two to 512 entities, at least 21 released rows per
entity, 32 complete seven-day windows in total and at most 100,000 rows.
Give the model one to eight pairs and finite numeric inputs. Each entity
needs a varying outcome. Specify `model_task="regression"` for counts.

### What goes into a forecast

Each shop has a typical level and scale. The model learns how the last
readings, weekday and prices relate to orders on that scale. It shares
one set of coefficients across shops and shrinks the shop-specific
adjustments toward zero. It converts the prediction back to orders and
clips this part at zero when all training outcomes were nonnegative.

- `stabilize="drivers"` combines 55% of this estimate with 45% of a
  CatBoost fit on the original columns and shop identity. By default it
  fits 60 trees of depth four. A new shop, missing input or off-grid
  date uses the tree estimate alone.
- `stabilize="drivers_only"` fits just the NumPy regression. It refuses
  a query that needs the tree fallback. The same install extra works
  for both options.
- Omit `stabilize` to keep the usual model. Compare all three on earlier
  cutoffs and inspect the worst weeks as well as average error. Sudden
  seasonal changes can make the pooled estimate unreliable.

For a breakdown, fit `PyraBoost(stabilize="drivers")` with the same
arguments, passing `features` in place of `columns` and `task="regression"`
to the constructor. Call `predict_components(today)` on the cutoff rows.
`center`, `lag_effect`, `weekday_effect` and `driver_effect` sum to the
regression estimate before clipping. `tree_weight` shows when the model
switched to trees alone. These terms cannot establish the causal
effect of a price change.

## How the default works

1. **A starting estimate.** Usually a linear trend with a penalty, kept only when it
   looks likely to hold on new rows. If some columns already track the target, the
   model learns the change from one of them instead.
2. **CatBoost.** The trees start from that estimate and learn what is left. The
   number of trees, their depth and the learning rate follow from the size and the
   kind of the data.
3. **Extra terms on a table.** A smooth curve may be added on up to 1,024 rows, and
   bends in single columns and products of two columns on up to 4,096. For classes,
   three more CatBoost models trained on parts of the rows may set how sure the
   probabilities are, and the nearest training rows may have a say.
4. **History on a panel.** For numbers and for two classes, the trees also see the
   entity's last released outcome, its average, how many there are and the average
   over all entities. When every entity has a row at every step, and the outcome
   arrives one or two steps later, a pooled forecast of the next change may be mixed
   in.

Every extra has a rule that can leave it out. `model.info_` lists what was used:

```python
model.info_["backend"], model.info_["iterations"], model.info_["effective_stabilize"]
```

## Compare it on your own decisions

Replay a few past cutoffs. At each one, fit on what was known and score the
decisions of that day.

```python
from catboost import CatBoostRegressor

features = ["orders", "weekday"]
errors = {"last value": [], "CatBoost": [], "PyraBoost": []}
for cutoff in range(80, 115, 5):
    known = sales.filter(pl.col("day") < cutoff, pl.col("known") <= cutoff)
    today = sales.filter(pl.col("day") == cutoff)
    truth = today["target"].to_numpy()

    plain = CatBoostRegressor(verbose=False, thread_count=1, allow_writing_files=False)
    plain.fit(known[features].to_numpy(), known["target"].to_numpy())
    pyra = PyraBoost().fit(
        sales, entity="shop", time="day", features=features,
        target="target", known_at="known", as_of=cutoff,
    )
    forecasts = {
        "last value": today["orders"].to_numpy(),
        "CatBoost": plain.predict(today[features].to_numpy()),
        "PyraBoost": pyra.predict(today),
    }
    for name, forecast in forecasts.items():
        errors[name].append(np.abs(forecast - truth).mean())

{name: float(np.mean(e)) for name, e in errors.items()}
```

The data above are made up, so the errors it prints say nothing about yours. Use the
error that matters for your decision, and enough cutoffs that one odd week does not
settle it.

## Settings that matter

| Setting | Default | When to change it |
| --- | --- | --- |
| `task` | `"auto"` | Set `"regression"` or `"classification"` when the target is made of whole numbers. |
| `iterations`, `depth`, `learning_rate` | chosen from the data | Set them for a shorter or a larger CatBoost model. Setting any of them turns off the extra terms and the automatic pooled forecasts. |
| `stabilize` | `"auto"` | Panels only. `"none"` leaves out the pooled forecasts. `"discount"` and `"pooled"` shrink forecasts toward the last released outcome when past changes did not come true. |
| `smoothing` | `"auto"` | `"none"` leaves out the smooth curve. `"adaptive"`, for numbers on a table, decides how much of it to keep, and `predict_components` then returns the prediction with and without it. |
| `combination` | `"tables"` | `"none"` leaves out the additive terms. |
| `threads` | `1` | More CPU threads for CatBoost. |

For a target that moves around a known level, `fit(..., anchor="orders")` learns the
change from that column and adds it back.

If you keep a log of your past forecasts, `with_change_calibration` compares them
with what happened and returns a copy that keeps only the share of each forecast
change that proved right.

`help(PyraBoost)` describes the other options. They exist for experiments: start
with the defaults.

## When not to use it

- **Time matters but you use `fit(X, y)`.** A plain table has no clock, and some
  steps hold out random rows. Use the panel form, or split by date yourself.
- **You need to explain each prediction.** The result is a sum of several models. A
  single CatBoost model or a linear model is easier to explain.
- **You have many thousands of rows.** The extra terms for numbers switch off above
  4,096 rows. What remains is a starting estimate and CatBoost, so plain CatBoost is
  the simpler choice.
- **You need prediction intervals.** PyraBoost returns one number per row.
- **The training rows are private and the model file is shared.** Models for classes
  and models with a smooth curve can store a copy of the training rows.
