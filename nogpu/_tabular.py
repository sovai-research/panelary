"""Generation A for tables and for snapshots of dated observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl

from nogpu._internal._meter import billed, note_size

from ._inputs import Prepared, _raw_frame, _records, cutoff_expr, prepare

_Columns = str | Sequence[str] | None


def _numeric(p: Prepared, names: list[str], *, explicit: bool) -> list[str]:
    schema = p.frame.schema
    out = [c for c in names if schema[c].is_numeric() or schema[c] == pl.Boolean]
    if explicit and len(out) != len(names):
        raise ValueError("Choose numeric or boolean columns for this model")
    if not out:
        raise ValueError("No numeric features remain. Pass numeric columns=.")
    return out


def _matrix(p: Prepared, names: list[str]) -> np.ndarray:
    note_size(p.frame.height, len(names))
    return p.frame.select(names).cast(pl.Float64).to_numpy()


def _keys(p: Prepared) -> list[str]:
    keys = [] if p.synthetic_entity and p.kind == "series" else [p.entity]
    return keys if p.kind in ("matrix", "table") else [*keys, p.time]


@billed("PyraCluster")
def cluster_a(
    data: Any,
    *,
    n_clusters: int | None = None,
    columns: _Columns = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    by: str | None = None,
    **options: Any,
) -> pl.DataFrame:
    """Group numeric rows or entity histories with PyraCluster.

    Parameters
    ----------
    data
        A matrix, table, series, panel or tensor. For panels use entity and
        time to name the keys and columns to choose the measurements.
    n_clusters
        Number of groups. The model estimates it when omitted.
    by
        Panels and tensors compare histories, or use "latest" for a snapshot
        with just one row per entity. Either mode can be chosen explicitly.
        Matrices, tables and single series compare individual rows.
    as_of, available_at
        Observation cutoff and optional release column. Only fit on the
        available training window. A cluster is a description of that window,
        so applying its label to earlier dates would leak information.
    **options
        Options for PyraCluster or the panel cluster function.

    Returns
    -------
    polars.DataFrame
        Row keys and cluster for a table, or one group per entity.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.cluster_a([[0, 0], [0, 1], [8, 9], [9, 9]], n_clusters=2).height
    4
    """
    from nogpu import pyra

    p = prepare(
        data,
        task="cluster",
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    names = _numeric(p, p.columns, explicit=columns is not None)
    if p.kind in ("panel", "tensor"):
        if by is None:
            by = (
                "latest"
                if p.frame[p.entity].n_unique() == p.frame.height
                else "history"
            )
        return pyra.cluster(
            p.frame,
            entity=p.entity,
            time=p.time,
            columns=names,
            n_clusters=n_clusters,
            by=by,
            **options,
        )
    if by not in (None, "rows"):
        raise ValueError("Use by='history' or 'latest' on a panel with entity and time")
    labels = pyra.PyraCluster(n_clusters, **options).fit_predict(_matrix(p, names))
    return p.frame.select(_keys(p)).with_columns(
        pl.Series("cluster", labels, dtype=pl.Int32)
    )


@billed("PyraMap")
def reduce_a(
    data: Any,
    *,
    columns: _Columns = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    by: str | None = None,
    **options: Any,
) -> pl.DataFrame:
    """Draw a two-dimensional PyraMap of the supplied training window.

    Parameters
    ----------
    data
        Numeric matrix or table, or a panel with entity and time columns.
        Each row of an ordinary table or single series becomes a point.
    by
        For panels and tensors, "latest" uses each entity's latest row and
        scales columns by default. "history" lays out complete, aligned
        histories in date order, in their original units. A single measurement
        defaults to "history" and several measurements to "latest".
    as_of, available_at
        Cut the data before fitting. A map reads the entire visible window,
        so its coordinates are valid only for this snapshot.
    **options
        Options for PyraMap or the panel map function.

    Returns
    -------
    polars.DataFrame
        Row or entity keys, map_0 and map_1.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.reduce_a([[0, 1], [1, 1], [2, 5], [8, 3], [9, 9]]).height
    5
    """
    from nogpu import pyra

    p = prepare(
        data,
        task="reduce",
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    names = _numeric(p, p.columns, explicit=columns is not None)
    if p.kind in ("panel", "tensor"):
        if by is None:
            by = "latest" if len(names) > 1 else "history"
        if by == "latest":
            return pyra.map(
                p.frame, entity=p.entity, time=p.time, columns=names, **options
            )
        if by != "history":
            raise ValueError("Use by='latest' or 'history' on a panel")
        # Keys are unique. This size check rules out every missing date
        # without constructing a potentially very large entity/date grid.
        frame = p.frame.sort(p.entity, p.time)
        keys = frame.select(p.entity).unique(maintain_order=True)
        if keys.height * frame[p.time].n_unique() != frame.height:
            raise ValueError("Mapping histories needs the same dates for every entity")
        x = frame.select(names).cast(pl.Float64).to_numpy().reshape(keys.height, -1)
        note_size(*x.shape)
    else:
        if by not in (None, "rows"):
            raise ValueError(
                "Use by='history' or 'latest' on a panel with entity and time"
            )
        keys, x = p.frame.select(_keys(p)), _matrix(p, names)
    xy = pyra.PyraMap(**options).fit_transform(x)
    return keys.with_columns(map_0=xy[:, 0], map_1=xy[:, 1])


def _candidates(p: Prepared, target: str, columns: _Columns) -> list[str]:
    if target in (p.entity, p.time, p.known_at, p.available_at):
        raise ValueError("Use separate columns for the target and the keys or clocks")
    if target not in p.frame.columns:
        raise ValueError(f"Missing target column: {target!r}")
    if columns is not None and target in p.columns:
        raise ValueError("The target cannot be a feature")
    names = [c for c in p.columns if c != target]
    if not names:
        raise ValueError("At least one feature besides the target is required")
    return names


def _labelled(frame: pl.DataFrame, target: str) -> pl.Expr:
    y = pl.col(target)
    if frame.schema[target].is_float():
        y = y.fill_nan(None)
    return y.is_not_null()


def _training(p: Prepared, target: str, as_of: Any) -> pl.DataFrame:
    """Identical label eligibility for selection and prediction at a cutoff."""
    frame, known_at = p.frame, p.known_at
    if p.kind not in ("table", "matrix"):
        if known_at is None or as_of is None:
            raise ValueError("Dated fits require both known_at= and as_of=")
        time_dtype, release_dtype = frame.schema[p.time], frame.schema[known_at]
        if release_dtype == pl.Null:
            raise ValueError("No released labels in known_at")
        if time_dtype.is_numeric() != release_dtype.is_numeric():
            raise ValueError("time and known_at must share the same clock")
        cutoff = cutoff_expr(time_dtype, as_of)
        frame = frame.filter(pl.col(p.time) < cutoff, pl.col(known_at) <= cutoff)
    frame = frame.filter(_labelled(frame, target))
    if known_at is not None and frame.filter(pl.col(known_at) <= pl.col(p.time)).height:
        raise ValueError("known_at must be after each training decision")
    if frame.is_empty():
        raise ValueError("No labelled training rows were available")
    return frame


def _fit_rows(
    data: Any, p: Prepared, target: str, as_of: Any, columns: _Columns
) -> tuple[pl.DataFrame, list[str]]:
    """Infer raw training predictors independently of the unlabelled rows."""
    names = _candidates(p, target, columns)
    train = _training(p, target, as_of)
    if train.height == p.frame.height or not (
        isinstance(data, Mapping) or _records(data)
    ):
        return train, names
    # In a list or mapping even one unlabelled text cell can turn a numeric
    # column into a string. Recover native values and the feature set from
    # training positions, keeping the original row ids in the query view.
    raw = _raw_frame(
        data,
        task="predict",
        target=target,
        as_of=as_of,
        kind=p.kind,
        time=None if p.synthetic_time else p.time,
        entity=None if p.synthetic_entity else p.entity,
        known_at=p.known_at,
        available_at=p.available_at,
    )
    if raw.height != train.height:
        raise ValueError("Inconsistent supervised training rows")
    if columns is None:
        names = [name for name in names if name in raw]
    if not names or any(name not in raw for name in names):
        raise ValueError("Training rows need at least one feature besides the target")
    return train.with_columns(raw[name] for name in [*names, target]), names


@billed("PyraSelect")
def select_a(
    data: Any,
    *,
    target: str,
    k: int | None = None,
    columns: _Columns = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    known_at: str | None = None,
    available_at: str | None = None,
    kind: str | None = None,
    **options: Any,
) -> list[str]:
    """Rank numeric or boolean training features with PyraSelect.

    Parameters
    ----------
    data, target
        Training rows and the label column. Fit this again inside every fold.
    k
        Maximum number of features. Defaults to ten or the available count.
    as_of, known_at, available_at
        Dated rows need a cutoff and the label release column. Only earlier
        decisions with outcomes known by the cutoff take part. Pass the
        feature release column separately if predictors can arrive late.
    **options
        PyraSelect options. For integer labels specify classification.

    Returns
    -------
    list of str
        Chosen feature names, strongest first.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.select_a({"x": [0, 0, 1, 1], "y": [False, False, True, True]}, target="y")
    ['x']
    """
    from nogpu import pyra

    p = prepare(
        data,
        task="select",
        label=target,
        known_at=known_at,
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        kind=kind,
    )
    train, names = _fit_rows(data, p, target, as_of, columns)
    names = _numeric(replace(p, frame=train), names, explicit=columns is not None)
    return pyra.select(
        train,
        target=target,
        columns=names,
        k=min(10, len(names)) if k is None else k,
        entity=p.entity,
        time=p.time,
        **options,
    )


def _query(
    p: Prepared, new_data: Any, names: list[str], target: str, as_of: Any
) -> Prepared:
    table = p.kind in ("matrix", "table")
    if new_data is not None:
        query = prepare(
            new_data,
            task="predict",
            columns=names,
            entity=None if p.synthetic_entity else p.entity,
            time=None if table else p.time,
            available_at=p.available_at,
            kind="table" if table else p.kind,
        )
        if not table:
            cutoff = cutoff_expr(p.frame.schema[p.time], as_of)
            if query.frame.filter(pl.col(query.time) != cutoff).height:
                raise ValueError("All prediction rows must be dated exactly at as_of")
        return query

    if table:
        rows = p.frame.filter(~_labelled(p.frame, target))
        if rows.is_empty():
            raise ValueError("Pass new_data= to predict or leave target values missing")
    else:
        cutoff = cutoff_expr(p.frame.schema[p.time], as_of)
        rows = p.frame.filter(pl.col(p.time) == cutoff)
        if rows.is_empty():
            raise ValueError(
                "No prediction rows at as_of. Supply those rows in new_data=."
            )
    return replace(p, frame=rows)


@billed("PyraBoost")
def predict_a(
    data: Any,
    *,
    target: str,
    new_data: Any = None,
    columns: _Columns = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    known_at: str | None = None,
    available_at: str | None = None,
    kind: str | None = None,
    categorical: Sequence[str] | None = None,
    model_task: str | None = None,
    driver_pairs: dict[str, str] | None = None,
    policy: str = "fixed",
    **options: Any,
) -> pl.DataFrame:
    """Predict numbers or classes with PyraBoost on the CPU.

    Parameters
    ----------
    data, target
        Training data and the target name. An undated table treats rows as
        exchangeable. It trains on labelled rows only.
    new_data
        Separate rows to score. Without these, predict the unlabelled rows
        of a table or the rows dated exactly at the panel cutoff. A target
        in the prediction rows is never a feature.
    columns, categorical
        Predictors and optional categorical names. Choose only information
        available at the decision. Text and categories work directly.
    as_of, known_at, available_at
        A dated fit needs the cutoff and each label's release time. Train
        only on earlier decisions with released outcomes. An optional feature
        release column checks that inputs existed at each decision.
    model_task
        "auto", "regression" or "classification". Use this name in a plan
        since its task argument already names the operation.
    driver_pairs
        In ``stabilize="drivers"`` or ``"drivers_only"``, optionally map the earlier
        to the later column of each pair. Both must be known by the decision.
    **options
        PyraBoost constructor options, including task and seed.
    policy
        Pinned calls require "fixed". Pass policy="adaptive" to ng.predict
        for a local comparison using only earlier observations.

    Returns
    -------
    polars.DataFrame
        Row or panel keys and one prediction per requested row.

    Raises
    ------
    ImportError
        Install the optional model with ``pip install 'nogpu[pyraboost]'``.
    ValueError
        If the training or prediction rows cannot be identified.

    Examples
    --------
    >>> from nogpu import ng
    >>> sample = {"x": list(range(20)), "y": [v / 2 for v in range(19)] + [None]}
    >>> ng.predict_a(sample, target="y").height
    1
    """
    if policy != "fixed":
        raise ValueError(
            "Pinned predict_a requires policy='fixed'. Use ng.predict for adaptive selection."
        )
    from nogpu import pyra

    p = prepare(
        data,
        task="predict",
        label=target,
        known_at=known_at,
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        kind=kind,
    )
    train, names = _fit_rows(data, p, target, as_of, columns)
    query = _query(p, new_data, names, target, as_of)
    rows = query.frame
    if model_task is not None:
        if "task" in options:
            raise ValueError("Pass only one of task and model_task")
        options["task"] = model_task
    model = pyra.PyraBoost(**options)
    try:
        if p.kind in ("matrix", "table"):
            model.fit(
                train.select(names),
                train[target],
                categorical=categorical,
                driver_pairs=driver_pairs,
            )
            predictions = model.predict(rows.select(names))
        else:
            model.fit(
                train,
                features=names,
                target=target,
                known_at=p.known_at,
                as_of=as_of,
                entity=p.entity,
                time=p.time,
                available_at=p.available_at,
                categorical=categorical,
                driver_pairs=driver_pairs,
            )
            fields = [p.entity, p.time, *names]
            if p.available_at:
                fields.append(p.available_at)
            predictions = model.predict(rows.select(fields))
    except ImportError as exc:
        raise ImportError(
            "PyraBoost needs the optional dependencies. "
            "Run pip install 'nogpu[pyraboost]'."
        ) from exc
    return rows.select(_keys(query)).with_columns(pl.Series("prediction", predictions))


def features(
    data: Any,
    *,
    columns: _Columns = None,
    target: str | None = None,
    method: str | None = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    known_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    **options: Any,
) -> pl.DataFrame:
    """Build a feature table with no fitted statistics or forward windows.

    Parameters
    ----------
    data, columns, target
        Pass the predictors known at each row. Naming a target excludes it
        from both current and lagged features.
    method
        Independent samples return numeric columns directly ("raw").
        Histories use NoGPU's per-entity "delay" or "spectral" features.
        Delay includes the current reading as lag zero.
    as_of, available_at, known_at
        Observation cutoff and optional feature and target release columns.
        Both release columns are excluded from the features. When a label
        clock is present, name the target or list the predictors explicitly.
    **options
        Parameters for the trailing transform, such as lags or window.

    Returns
    -------
    polars.DataFrame
        Keys and features for each visible observation.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.features([1, 2, 3], lags=2)["value__lag_1"].to_list()[1:]
    [1.0, 2.0]
    """
    import nogpu as pn

    p = prepare(
        data,
        task="features",
        known_at=known_at,
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    if p.known_at and target is None and columns is None:
        raise ValueError(
            "Pass target= or columns= to keep unreleased labels out of features"
        )
    names = p.columns if target is None else _candidates(p, target, columns)
    names = _numeric(p, names, explicit=columns is not None)
    table = p.kind in ("matrix", "table")
    if method is None:
        method = "raw" if table else "delay"
    if method == "raw":
        if options:
            raise ValueError("Raw features take no transformation options")
        return p.frame.select(*_keys(p), *names)
    if table or method not in ("delay", "spectral"):
        raise ValueError("Delay and spectral features need an ordered series or panel")
    options.setdefault("dtype", pl.Float64)
    # Only predictors reach the transform, even when keep_features=True.
    transformed = pn.features(
        p.frame.select(p.entity, p.time, *names),
        method=method,
        columns=names,
        entity=p.entity,
        time=p.time,
        **options,
    )
    result = (
        transformed if isinstance(transformed, pl.DataFrame) else transformed.collect()
    )
    if p.synthetic_entity and p.kind == "series":
        result = result.drop(p.entity)
    return result
