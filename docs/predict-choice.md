# Adaptive prediction

Use `ng.predict(..., policy="adaptive")` to compare PyraBoost with two simple
CPU models on earlier labelled examples. The default `ng.predict()` and the
pinned `ng.predict_a()` continue to use PyraBoost. Install
`nogpu[pyraboost]` for these calls.

```python
from nogpu import ng

history = {
    "time": list(range(60)),
    "known_at": list(range(2, 62)),
    "x": list(range(60)),
    "y": [2.5 * i + 0.3 for i in range(60)],
}
result = ng.predict(
    history,
    target="y",
    as_of=59,
    known_at="known_at",
    model_task="regression",
    policy="adaptive",
)
```

The example predicts the outcome at step 59. Its label arrives at step 61.
Step 57 is the last decision with a known outcome. Set `available_at` as
well if predictors can arrive late. For every event NoGPU keeps the latest
version available at that event. A later correction cannot rewrite it.

## What gets compared

| Candidate | Regression | Classification |
| --- | --- | --- |
| `predict_a` | PyraBoost with your options | PyraBoost with your options |
| `ridge` | Standardized linear ridge | One-hot ridge with the largest class score |
| `mean` or `majority` | Training mean | Most frequent training label |

Each model learns from the same training rows for a given block. Ridge
uses training means for missing features and training standard deviations
for scaling. An empty training column contributes zero. The intercept is
unpenalized and the ridge penalty is one. Each fold builds its own class
list. Set `model_task` to disambiguate integer labels.

## Which rows can affect the decision

- **Dated data** require `as_of` and `known_at`. Only outcomes released by
  `as_of` from earlier decisions can be evaluated. Split the last twelve
  eligible decision times into three blocks of four. Before each block,
  fit only on earlier decisions with outcomes released by the block's first
  time. Freeze the fit through the block. Predict each date together, keeping
  every entity at a given time on the same side of the split.
- **Undated tables** use the final 24 labelled rows in input order, in three
  blocks of eight. Each fit uses the labelled prefix preceding its block.
  Supply `new_data` or leave the prediction rows unlabelled. Query rows
  never contribute training statistics or validation scores.

Each block contributes equally. Loss is mean absolute error for regression
or the fraction of misclassified rows for classification. A control must
beat PyraBoost on at least two blocks and reduce average loss by more than
5%. The qualifying control with the lowest average loss wins. Otherwise
PyraBoost stays selected. The selected model fits once more on all eligible
training rows.

The comparison requires at least 24 training rows before each block.
Categorical predictors, a change in the inferred task, an unsupported block
or insufficient history keep PyraBoost. To bound the extra work, the
comparison covers up to 20,000 training rows, 128 numeric or boolean
predictors and 32 training classes.

## Reading the decision

`selected` and `reason` describe one choice for the whole query. `scores`
holds average losses and `wins` counts strict wins against PyraBoost.
`work.blocks` counts completed blocks and `work.matched` counts validation
outcomes. `work.fits` counts PyraBoost fits and `work.controls` counts
control fits, including the planned final model. `work.rows` counts
training rows once per split and once for the final fit.

These scores helped choose the model. To measure how well the policy
generalizes, reserve a separate test period and replay each decision with
its own release cutoff.
