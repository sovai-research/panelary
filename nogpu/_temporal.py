"""Generation A for series and panels, using the measured Pyra models."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from datetime import date
from typing import Any, cast

import polars as pl

from ._inputs import Prepared, prepare


def _visible(
    out: pl.DataFrame, data: Prepared, *, events: bool = False
) -> pl.DataFrame:
    """Hide internal keys. A change needs its location even on an undated array."""
    if data.synthetic_entity:
        out = out.drop(data.entity)
    if data.synthetic_time:
        if events:
            return out.rename({data.time: "step"}) if data.time != "step" else out
        out = out.drop(data.time)
    return out


def _check_reports(data: Prepared, live: bool) -> None:
    """An as-of snapshot can contain revisions to earlier rows."""
    if data.available_at is None:
        return
    if data.frame.select((pl.col(data.available_at) > pl.col(data.time)).any()).item():
        message = (
            "Some readings were published after their event time. This snapshot "
            "contains information unavailable on earlier rows. Replay with "
            "as_of set to each decision date for historical decisions."
        )
        if live:
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=3)


def _origin_histories(
    data: Any, prepared: Prepared
) -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]:
    """Yield each set of forecast keys and its entire eligible training panel."""
    ent, tim, posted = prepared.entity, prepared.time, prepared.available_at
    frame = prepared.frame
    ends = (
        frame.group_by(ent)
        .agg(pl.col(tim).max())
        .sort(tim, ent, descending=[True, False])
    )
    groups = ends.partition_by(tim, maintain_order=True)
    if len(groups) == 1:
        # One common decision can use the explicitly requested as-of snapshot.
        yield ends, frame
        return

    from nogpu.pyra._forecast._model import MIN_ROWS

    for index, ending in enumerate(groups):
        # Stay in Polars so a nanosecond timestamp keeps its full precision.
        origin = ending[tim].head(1)
        cutoff = pl.lit(origin).first()
        history = frame.filter(pl.col(tim) <= cutoff) if index else frame
        replay = (
            posted is not None
            and history.select((pl.col(posted) > cutoff).any()).item()
        )
        if replay:
            # Filtering the latest revision would lose the earlier reading.
            # Resolve again from the raw versions known on this decision date.
            history = prepare(
                data,
                task="forecast",
                entity=ent,
                time=tim,
                columns=prepared.columns,
                available_at=posted,
                as_of=origin,
            ).frame
        if index:
            # Some later peers may not have enough history to participate yet.
            history = history.filter(pl.len().over(ent) >= MIN_ROWS)
        if replay and ending.join(history, on=[ent, tim], how="anti").height:
            raise ValueError(
                "Each series needs a reading at its own forecast origin and "
                f"at least {MIN_ROWS} rows published by then."
            )
        yield ending, history


def _forecast_origins(
    data: Any, prepared: Prepared, horizon: int, season: int
) -> pl.DataFrame:
    """Cut peer histories at each origin, including when the panel is ragged."""
    from nogpu import pyra

    ent, tim = prepared.entity, prepared.time
    multiple = len(prepared.columns) > 1
    if multiple and "target" in (ent, tim):
        raise ValueError("Rename the 'target' key before forecasting several columns.")

    results: dict[str, list[pl.DataFrame]] = {name: [] for name in prepared.columns}
    for ending, history in _origin_histories(data, prepared):
        for name in prepared.columns:
            forecast = pyra.forecast(
                history,
                horizon=horizon,
                column=name,
                season=season,
                entity=ent,
                time=tim,
            )
            if forecast.height != ending.height * int(horizon):
                forecast = forecast.join(ending.select(ent), on=ent, how="semi")
            if multiple:
                forecast = forecast.with_columns(target=pl.lit(name))
            results[name].append(forecast)

    # A later observation on one series must leave even the order of its
    # peers' rows intact. Keep targets in the caller's column order.
    return pl.concat(
        parts[0] if len(parts) == 1 else pl.concat(parts).sort(ent, "horizon")
        for parts in results.values()
    )


def forecast_a(
    data: Any,
    *,
    horizon: int = 1,
    column: str | None = None,
    columns: str | Sequence[str] | None = None,
    season: int = 1,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    live: bool = False,
    policy: str = "fixed",
) -> pl.DataFrame:
    """Forecast each selected series with PyraForecast.

    Parameters
    ----------
    data : array-like, series or table
        At least four finite readings per series. Supply evenly spaced rows.
    horizon, season : int
        Future steps and steps per cycle. Both default to one.
    column, columns : str or sequence of str, optional
        Choose one target with ``column`` or a subset with ``columns``. By
        default every numeric value column gets its own fit across entities.
    entity, time, time_axis, kind : optional
        Override inferred keys, array time axis or data layout.
    as_of, available_at, live : optional
        Inclusive decision cutoff and publication timestamp column.
        ``live=True`` rejects delayed reports for an event-time replay.
    policy
        Pinned calls require "fixed". Pass policy="adaptive" to ng.forecast
        for a local comparison using only earlier observations.

    Returns
    -------
    polars.DataFrame
        One row per series and step with ``horizon``, ``mean``, ``lower`` and
        ``upper``. Real keys are retained. Multiple targets add ``target``.
        Ranges for a single entity can be much too narrow.

    Raises
    ------
    ValueError
        For invalid keys, missing readings or too little history.

    Leak-safety
    -----------
    Use ``as_of`` for each backtest fold. With a common last event time,
    all series use the latest versions published by that cutoff, even if
    it falls later. When series end on different dates, each forecast uses
    only observations and revisions published by its own last event time.
    This applies to peers too. If the target's final reading was first
    published after that date, the call raises an error.

    Examples
    --------
    >>> from nogpu import ng
    >>> out = ng.forecast_a([3., 4., 5., 6., 7.], horizon=2)
    >>> out["horizon"].to_list()
    [1, 2]
    """
    if policy != "fixed":
        raise ValueError(
            "Pinned forecast_a requires policy='fixed'. Use ng.forecast for adaptive selection."
        )
    if column is not None:
        if not isinstance(column, str) or columns is not None:
            raise ValueError(
                "Use column='name' for one target or columns= for several."
            )
        columns = column
    if isinstance(data, pl.LazyFrame):
        # Every origin must replay the same input, even if it is a lazy scan.
        data = data.collect()
    prepared = prepare(
        data,
        task="forecast",
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    _check_reports(prepared, live)
    return _visible(_forecast_origins(data, prepared, horizon, season), prepared)


def impute_a(
    data: Any,
    *,
    columns: str | Sequence[str] | None = None,
    warmup: int | None = None,
    preset: str = "fast",
    season: Sequence[int] | None = (24, 168),
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    live: bool = False,
    policy: str = "fixed",
) -> pl.DataFrame:
    """Fill gaps after a fixed warm-up with PyraImpute.

    Parameters
    ----------
    data : array-like, series or table
        Mark gaps with null or NaN.
    columns : str or sequence of str, optional
        Numeric channels to learn from and fill together.
    warmup, preset, season : optional
        Learn from the first 200 rows for ``"fast"`` or 500 for ``"balanced"``
        unless ``warmup`` is given. Cycles default to 24 and 168 rows.
    entity, time, time_axis, kind : optional
        Override inferred keys, array time axis or data layout.
    as_of, available_at, live : optional
        Cut off event and publication times at ``as_of``. ``live=True`` rejects
        delayed reports that could change previous fills.
    policy
        Pinned calls require "fixed". Pass policy="adaptive" to ng.impute
        for a local comparison using only earlier observations.

    Returns
    -------
    polars.DataFrame
        Rows in entity and time order. Warm-up gaps remain missing.

    Raises
    ------
    ValueError
        For infinite values or when no entity with gaps clears the warm-up.

    Leak-safety
    -----------
    Each fill uses only its entity's current and earlier readings. For revised
    data, replay the snapshot at each decision date.

    Examples
    --------
    >>> from nogpu import ng
    >>> values = [float(i) for i in range(220)] + [None]
    >>> ng.impute_a(values)["value"].null_count()
    0
    """
    if policy != "fixed":
        raise ValueError(
            "Pinned impute_a requires policy='fixed'. Use ng.impute for adaptive selection."
        )
    from nogpu import pyra

    prepared = prepare(
        data,
        task="impute",
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    _check_reports(prepared, live)
    out = pyra.impute(
        prepared.frame,
        columns=prepared.columns,
        entity=prepared.entity,
        time=prepared.time,
        warmup=warmup,
        preset=preset,
        season=season,
    )
    return _visible(cast(pl.DataFrame, out), prepared)


def monitor_a(
    data: Any,
    *,
    columns: str | Sequence[str] | None = None,
    history: int | date = 200,
    anomaly: bool = False,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    live: bool = False,
) -> pl.DataFrame:
    """Watch each stream for changes as observations arrive with PyraMonitor.

    Parameters
    ----------
    data : array-like, series or table
        One or more complete series.
    columns : str or sequence of str, optional
        Numeric channels to watch together.
    history : int or date
        Initial rows or inclusive training end date. At least 32 rows.
    anomaly : bool
        Also flag individual unusual readings.
    entity, time, time_axis, kind : optional
        Override inferred keys, array time axis or data layout.
    as_of, available_at, live : optional
        Cut off event and publication times at ``as_of``. ``live=True`` rejects
        delayed reports that could change previous alarms.

    Returns
    -------
    polars.DataFrame
        Input rows with ``alarm``, ``alarm_score`` and ``regime``. Training
        rows have null outputs. ``anomaly=True`` adds two anomaly columns.

    Raises
    ------
    ValueError
        For missing values or insufficient history.

    Leak-safety
    -----------
    Each alarm uses its entity's current and previous rows. Replay the snapshot
    as of each decision date when readings can be revised.

    Examples
    --------
    >>> from nogpu import ng
    >>> stream = [float(i % 7) for i in range(64)]
    >>> ng.monitor_a(stream, history=40)["alarm"].null_count()
    40
    """
    from nogpu import pyra

    prepared = prepare(
        data,
        task="monitor",
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    _check_reports(prepared, live)
    out = pyra.monitor(
        prepared.frame,
        columns=prepared.columns,
        entity=prepared.entity,
        time=prepared.time,
        history=history,
        anomaly=anomaly,
    )
    return _visible(cast(pl.DataFrame, out), prepared)


def detect_a(
    data: Any,
    *,
    columns: str | Sequence[str] | None = None,
    normal: int | date | None = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    live: bool = False,
) -> pl.DataFrame:
    """Score a finished recording offline with PyraDetect.

    Parameters
    ----------
    data : array-like, series or table
        Complete recordings with at least 40 rows.
    columns : str or sequence of str, optional
        Numeric channels to inspect together.
    normal : int or date, optional
        Number of initial normal rows or their inclusive end date.
    entity, time, time_axis, kind : optional
        Override inferred keys, array time axis or data layout.
    as_of, available_at : optional
        Restrict the recording to the snapshot available by ``as_of``.
    live : bool
        Must be false. Use ``ng.monitor(..., anomaly=True)`` for live alerts.

    Returns
    -------
    polars.DataFrame
        Input rows with ``anomaly_score``. Larger values are more unusual.

    Raises
    ------
    ValueError
        For live use, missing values or insufficient history.

    Leak-safety
    -----------
    Offline only. Scores use the full recording through the cutoff, including
    rows after the one being scored. Never use them as forecasting features.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.detect_a([float(i % 7) for i in range(100)], normal=50).height
    100
    """
    if live:
        raise ValueError(
            "detect is offline. Use ng.monitor(..., anomaly=True) for live alerts."
        )
    from nogpu import pyra

    prepared = prepare(
        data,
        task="detect",
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    out = pyra.detect(
        prepared.frame,
        columns=prepared.columns,
        entity=prepared.entity,
        time=prepared.time,
        normal=normal,
    )
    return _visible(cast(pl.DataFrame, out), prepared)


def change_a(
    data: Any,
    *,
    columns: str | Sequence[str] | None = None,
    dependence: bool = False,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    live: bool = False,
) -> pl.DataFrame:
    """Locate historical changes offline with PyraChange.

    Parameters
    ----------
    data : array-like, series or table
        Complete recordings with at least 16 rows each.
    columns : str or sequence of str, optional
        Numeric channels to compare together.
    dependence : bool
        Also look for changes in relationships between channels.
    entity, time, time_axis, kind : optional
        Override inferred keys, array time axis or data layout.
    as_of, available_at : optional
        Restrict the recording to the snapshot available by ``as_of``.
    live : bool
        Must be false. Use ``ng.monitor`` for live alerts.

    Returns
    -------
    polars.DataFrame
        One row per change with its time and ``strength``. Undated arrays
        use a zero-based ``step``. Real entity identifiers are retained.

    Raises
    ------
    ValueError
        For live use, missing values or insufficient history.

    Leak-safety
    -----------
    Offline only. Every change uses the full recording through the cutoff.
    Later rows can move earlier changes.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.change_a([float(i % 7) for i in range(100)]).columns
    ['step', 'strength']
    """
    if live:
        raise ValueError("change is offline. Use ng.monitor for live alerts.")
    from nogpu import pyra

    prepared = prepare(
        data,
        task="change",
        entity=entity,
        time=time,
        columns=columns,
        as_of=as_of,
        available_at=available_at,
        time_axis=time_axis,
        kind=kind,
    )
    out = pyra.change(
        prepared.frame,
        columns=prepared.columns,
        entity=prepared.entity,
        time=prepared.time,
        dependence=dependence,
    )
    return _visible(out, prepared, events=True)
