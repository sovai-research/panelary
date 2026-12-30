"""Compile a serializable, local-only decision against eligible observations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import date, datetime
from importlib import metadata, util
from inspect import signature
from typing import Any

import numpy as np
import polars as pl

from . import __version__
from ._inputs import inspect, prepare
from ._tabular import _fit_rows, _query

_KEYS = {
    "entity",
    "time",
    "columns",
    "as_of",
    "available_at",
    "known_at",
    "time_axis",
    "kind",
}


def snapshot(data: Any) -> Any:
    if isinstance(data, pl.LazyFrame):
        return data.collect()
    from .core.panel_frame import PanelFrame

    if isinstance(data, PanelFrame):
        return PanelFrame(data.collect(), entity=data.entity_col, time=data.time_col)
    return data


def _plain(value: Any) -> Any:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Plans require JSON settings, dates and scalar values")


def differences(old: Any, new: Any, path: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        fields = []
        for key in sorted(old.keys() | new.keys()):
            name = f"{path}.{key}" if path else key
            if key not in old or key not in new:
                fields.append(name)
            else:
                fields.extend(differences(old[key], new[key], name))
        return fields
    return [] if old == new and type(old) is type(new) else [path]


def _digest(frame: pl.DataFrame) -> str:
    # Row order matters. Hash only the selected, visible values. Polars' row
    # hash is version-specific, so the version also participates in the plan.
    # Categorical codes and Enum dictionaries may include unseen categories.
    # Sign the visible values in a stable representation.
    text = [k for k, t in frame.schema.items() if t in (pl.Categorical, pl.Enum)]
    if text:
        frame = frame.with_columns(pl.col(text).cast(pl.String))
    h = hashlib.sha256(str(frame.schema).encode())
    h.update(frame.hash_rows(seed=0).to_numpy().tobytes())
    return h.hexdigest()


def execution_options(task: str, options: dict[str, Any]) -> dict[str, Any]:
    """Restore calendar boundaries that JSON stored as strings."""
    settings = options.copy()
    key = {"detect": "normal", "monitor": "history"}.get(task)
    if key and isinstance(settings.get(key), str):
        value = settings[key]
        settings[key] = (
            date.fromisoformat(value)
            if len(value) == 10
            else datetime.fromisoformat(value.replace("Z", "+00:00"))
        )
    if task == "predict" and settings.get("model_task") not in (
        None,
        "auto",
        "regression",
        "classification",
    ):
        raise ValueError("model_task must be auto, regression or classification")
    return settings


def compile_plan(
    data: Any,
    task: str,
    options: dict[str, Any],
    entry: tuple[Callable[..., Any], str, str, str | None],
) -> dict[str, Any]:
    func, model, scope, extra = entry
    if options.get("new_data") is not None:
        raise ValueError("Plans need prediction rows in data, without their labels")
    if scope == "retrospective" and options.get("live"):
        raise ValueError("Retrospective task. For live alerts use monitor.")
    signature(func).bind(data, **options)
    options = json.loads(json.dumps(options, allow_nan=False, default=_plain))
    execution_options(task, options)
    data = snapshot(data)
    keys = {k: v for k, v in options.items() if k in _KEYS}
    if options.get("column") is not None:
        if keys.get("columns") is not None:
            raise ValueError("Choose column or columns")
        keys["columns"] = options["column"]
    target = options.get("target")
    adaptive = options.get("policy") == "adaptive"
    view_task = "stream" if adaptive and task == "impute" else task
    p = prepare(data, task=view_task, label=target, **keys)
    if adaptive:
        from ._profile import profile

        view = profile(data, task=view_task, target=target, **keys)
    else:
        view = inspect(data, task=task, target=target, **keys)
    names = p.columns
    labels = query = None
    rows = p.frame
    if scope == "training":
        train, names = _fit_rows(
            data, p, options["target"], keys.get("as_of"), keys.get("columns")
        )
        rows = train
        labels = _digest(
            train.select(
                [
                    p.entity,
                    p.time,
                    options["target"],
                    *([p.known_at] if p.known_at else []),
                ]
            )
        )
        if task == "predict":
            requested = _query(p, None, names, options["target"], keys.get("as_of"))
            query = _digest(requested.frame.select([p.entity, p.time, *names]))
    if (
        options.get("live")
        and p.available_at
        and (p.frame[p.available_at] > p.frame[p.time]).any()
    ):
        raise ValueError("Delayed reports require replay at each decision date")
    if task == "forecast":
        for key in ("horizon", "season"):
            value = options.get(key, 1)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
    values = _digest(rows.select([p.entity, p.time, *names]))
    origins = None
    if task == "forecast" and p.available_at:
        # A correction can replace a value in the final snapshot but leave
        # the original relevant for an earlier entity. Bind each such history.
        from ._temporal import _origin_histories

        if p.frame.group_by(p.entity).agg(pl.col(p.time).max())[p.time].n_unique() > 1:
            digest = hashlib.sha256()
            for ending, history in _origin_histories(data, p):
                digest.update(_digest(ending).encode())
                digest.update(
                    _digest(history.select([p.entity, p.time, *names])).encode()
                )
            origins = digest.hexdigest()
    versions: dict[str, str | None] = {
        "nogpu": __version__,
        "numpy": np.__version__,
        "polars": pl.__version__,
    }
    optional = ["scipy"] if task in {"forecast", "cluster", "reduce", "predict"} else []
    if task == "predict":
        optional.extend(["catboost", "pandas"])
    for module in optional:
        versions[module] = (
            metadata.version(module) if util.find_spec(module) is not None else None
        )
    missing = [m for m in optional if versions[m] is None] if extra else []
    choice = {
        "policy": "fixed",
        "selected": func.__name__,
        "call": func.__name__,
        "model": model,
        "scope": scope,
        "extra": extra,
        "missing": missing,
        "reason": "Fixed default in the installed release. No data-dependent switch has qualified.",
    }
    decision = {
        "task": task,
        "options": options,
        "selection": choice,
        "input": view,
        "values": values,
        "training": labels,
        "query": query,
        "origins": origins,
        "versions": versions,
    }
    return decision


def sign(decision: dict[str, Any]) -> str:
    """Bind the settings, visible input and routing evidence together."""
    body = {k: v for k, v in decision.items() if k != "signature"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
