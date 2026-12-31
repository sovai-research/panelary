"""Conservative model selection from earlier, released supervised examples."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from ._inputs import Prepared, prepare
from ._internal._meter import billed, note_size
from ._tabular import _fit_rows, _keys, _query

_FOLDS = 3
_DATES = 4
_ROWS = 8
_MIN_TRAIN = 24
_NATIVE = "predict_a"


def _folds(
    p: Prepared, train: pl.DataFrame
) -> Iterator[tuple[pl.DataFrame, pl.DataFrame, Any]]:
    """Use labelled rows in table order, or whole dates with release checks."""
    if p.kind in ("table", "matrix"):
        if train.height >= _MIN_TRAIN + _FOLDS * _ROWS:
            for i in range(train.height - _FOLDS * _ROWS, train.height, _ROWS):
                yield train.head(i), train.slice(i, _ROWS), None
        return

    from .pyra._boost._input import series

    assert p.known_at is not None
    stamps = train[p.time].unique().sort().tail(_FOLDS * _DATES)
    if len(stamps) < _FOLDS * _DATES:
        return
    for i in range(0, len(stamps), _DATES):
        block = stamps.slice(i, _DATES)
        cutoff = pl.lit(block.head(1)).first()
        past = train.filter(pl.col(p.time) < cutoff, pl.col(p.known_at) <= cutoff)
        if past.height < _MIN_TRAIN:
            return
        test = train.filter(pl.col(p.time).is_in(block.implode())).sort(
            p.time, p.entity
        )
        # Keep nanoseconds even when PyraBoost takes a scalar timestamp.
        yield past, test, series(block.head(1)).iloc[0]


def _controls(
    train: pl.DataFrame,
    query: pl.DataFrame,
    names: list[str],
    target: str,
    classification: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean imputation, scaling, class encoding and ridge on train only."""
    x = train.select(names).cast(pl.Float64).to_numpy()
    test = query.select(names).cast(pl.Float64).to_numpy()
    if np.isinf(x).any() or np.isinf(test).any():
        raise ValueError("Infinite predictors")
    count = np.maximum(1, np.isfinite(x).sum(axis=0))
    location = np.nansum(x, axis=0) / count
    z = np.where(np.isnan(x), 0.0, x - location)
    scale = np.sqrt(np.square(z).sum(axis=0) / count)
    scale[scale == 0] = 1.0
    z = z / scale
    q = np.where(np.isnan(test), 0.0, (test - location) / scale)

    if classification:
        labels, codes = np.unique(train[target].to_numpy(), return_inverse=True)
        if len(labels) > 32:
            raise ValueError("Too many classes for the ridge comparison")
        y = np.eye(len(labels))[codes]
    else:
        y = train[target].cast(pl.Float64).to_numpy()[:, None]
    base = y.mean(axis=0)
    # Matrix right-hand side, including one response column for regression.
    coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - base))
    score = base + q @ coef
    if not np.isfinite(score).all():
        raise ValueError("Non-finite control prediction")
    if classification:
        return labels[score.argmax(axis=1)], np.repeat(labels[base.argmax()], len(q))
    return score[:, 0], np.repeat(base[0], len(q))


@dataclass(frozen=True)
class _Problem:
    p: Prepared
    target: str
    names: list[str]
    categorical: Any
    driver_pairs: dict[str, str] | None
    options: dict[str, Any]

    def native(
        self, train: pl.DataFrame, query: pl.DataFrame, cutoff: Any
    ) -> tuple[np.ndarray, str]:
        """Run the same PyraBoost fit as predict_a at the supplied origin."""
        from nogpu import pyra

        model = pyra.PyraBoost(**self.options)
        p, names = self.p, self.names
        if p.kind in ("table", "matrix"):
            model.fit(
                train.select(names),
                train[self.target],
                categorical=self.categorical,
                driver_pairs=self.driver_pairs,
            )
            predictions = model.predict(query.select(names))
        else:
            model.fit(
                train,
                features=names,
                target=self.target,
                known_at=p.known_at,
                as_of=cutoff,
                entity=p.entity,
                time=p.time,
                available_at=p.available_at,
                categorical=self.categorical,
                driver_pairs=self.driver_pairs,
            )
            fields = [p.entity, p.time, *names]
            if p.available_at:
                fields.append(p.available_at)
            # Test blocks are sorted and final queries contain only one time.
            # No prediction call ever receives a later date's predictors.
            batches = query.select(fields).partition_by(p.time, maintain_order=True)
            predictions = np.concatenate([model.predict(batch) for batch in batches])
        return predictions, model.task_

    def compare(self, train: pl.DataFrame, audit: dict[str, Any]) -> str:
        """Fill in evidence and return a reason if the baseline must be kept."""
        if self.categorical or any(
            not train.schema[name].is_numeric() and train.schema[name] != pl.Boolean
            for name in self.names
        ):
            return "The controls require numeric or boolean predictors."
        if train.height > 20_000 or len(self.names) > 128:
            return "The comparison budget is 20,000 training rows and 128 predictors."
        work = audit["work"]
        problem = None
        errors = []
        for past, test, cutoff in _folds(self.p, train):
            if past[self.target].n_unique() < 2:
                return "An earlier training prefix has only one outcome."
            work["fits"] += 1
            work["rows"] += past.height
            native, role = self.native(past, test, cutoff)
            if problem is not None and role != problem:
                return "The inferred prediction task changed between folds."
            problem = role
            classes = role == "classification"
            work["controls"] += 2
            ridge, constant = _controls(past, test, self.names, self.target, classes)
            # The validation target first enters the calculation here.
            actual = test[self.target].to_numpy()
            guesses = (native, ridge, constant)
            if classes:
                errors.append([np.mean(pred != actual) for pred in guesses])
            else:
                y = actual.astype(float)
                errors.append([np.mean(np.abs(pred - y)) for pred in guesses])
            work["matched"] += test.height
            work["blocks"] += 1
        if len(errors) < _FOLDS:
            return (
                "Three earlier blocks with at least 24 training rows each are required."
            )
        if not np.isfinite(errors).all():
            return "A validation block had a non-finite error."

        # Confirm the task at the final fit only after every fold has been
        # scored. Never use a class dictionary from the final fit in a fold.
        if self.options.get("task", "auto") == "auto":
            from .pyra._boost._input import is_class_target, series

            labels = series(train[self.target])
            if is_class_target(labels, labels.to_numpy()) != classes:
                return "The inferred prediction task changed at the final fit."
        if classes and train[self.target].n_unique() > 32:
            return "The controls support at most 32 training classes."

        names = (_NATIVE, "ridge", "majority" if classes else "mean")
        losses = np.asarray(errors)
        average = losses.mean(axis=0)
        wins = (losses < losses[:, :1]).sum(axis=0)
        audit["metric"] = "error_rate" if classes else "mae"
        audit["scores"] = dict(zip(names, average.tolist(), strict=True))
        audit["wins"] = {name: int(wins[i]) for i, name in enumerate(names) if i}
        qualified = [
            i for i in (1, 2) if wins[i] >= 2 and average[i] < 0.95 * average[0]
        ]
        if not qualified:
            return "No control won two blocks and lowered average loss by over 5%."
        audit["selected"] = names[min(qualified, key=lambda i: average[i])]
        return "The selected control won at least two blocks and lowered average loss by over 5%."


@billed("AdaptivePredict")
def choose_predict(
    data: Any, *, options: dict[str, Any], run: bool
) -> tuple[dict[str, Any], pl.DataFrame | None]:
    """Choose one supervised predictor from three earlier validation blocks.

    Parameters
    ----------
    data
        Labelled examples and optionally the query rows.
    options
        Keyword arguments for predict_a.
    run
        Also fit the selected model and predict the query rows if true.

    Returns
    -------
    tuple
        Aggregate decision report and optional predictions keyed as in predict_a.

    Raises
    ------
    ValueError
        If training or query rows are invalid.
    ImportError
        When a PyraBoost fit requires missing optional dependencies.

    Leak-safety
    -----------
    Training stops before each dated block and only uses outcomes published by
    its start. Tables use expanding prefixes of labelled rows. No query enters
    the comparison, training transforms or class dictionaries.
    """
    from nogpu import pyra

    kwargs = options.copy()
    if "target" not in kwargs:
        raise TypeError("Pass target= for prediction")
    target = kwargs.pop("target")
    keys = ("columns", "entity", "time", "as_of", "known_at", "available_at", "kind")
    args = {key: kwargs.pop(key, None) for key in keys}
    p = prepare(data, task="predict", label=target, **args)
    train, names = _fit_rows(data, p, target, args["as_of"], args["columns"])
    query = _query(p, kwargs.pop("new_data", None), names, target, args["as_of"])
    note_size(train.height, len(names))
    task = kwargs.pop("model_task", None)
    if task is not None:
        if "task" in kwargs:
            raise ValueError("Pass only one of task and model_task")
        kwargs["task"] = task
    spec = _Problem(
        p,
        target,
        names,
        kwargs.pop("categorical", None),
        kwargs.pop("driver_pairs", None),
        kwargs,
    )
    pyra.PyraBoost(**kwargs)._check_options()
    work = {"fits": 0, "controls": 0, "matched": 0, "blocks": 0, "rows": 0}
    audit: dict[str, Any] = {
        "task": "predict",
        "policy": "adaptive",
        "selected": _NATIVE,
        "work": work,
        "metric": None,
        "scores": {},
        "wins": {},
    }
    try:
        try:
            audit["reason"] = spec.compare(train, audit)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            audit["reason"] = "An earlier block could not support all three predictors."
        selected = audit["selected"]
        audit["counts"] = {selected: 1}
        work["rows"] += train.height
        work["fits" if selected == _NATIVE else "controls"] += 1
        if not run:
            return audit, None
        if selected == _NATIVE:
            result, _ = spec.native(train, query.frame, args["as_of"])
        elif selected == "ridge":
            result, _ = _controls(
                train, query.frame, names, target, audit["metric"] == "error_rate"
            )
        elif selected == "majority":
            labels, counts = np.unique(train[target].to_numpy(), return_counts=True)
            result = np.repeat(labels[counts.argmax()], query.frame.height)
        else:
            mean = train[target].cast(pl.Float64).to_numpy().mean()
            result = np.repeat(mean, query.frame.height)
    except ImportError as exc:
        raise ImportError(
            "Run pip install 'nogpu[pyraboost]' to use adaptive prediction."
        ) from exc
    return audit, query.frame.select(_keys(query)).with_columns(
        pl.Series("prediction", result)
    )
