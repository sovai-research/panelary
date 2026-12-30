"""Point-in-time summaries for a second table of versioned events."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import fsum, isfinite
from typing import Any

import polars as pl

from ._inputs import _clock


def history_features(
    data: pl.DataFrame,
    events: pl.DataFrame,
    *,
    entity: str,
    time: str,
    column: str,
    available_at: str,
    window: int = 16,
) -> pl.DataFrame:
    """Summarise past events at each decision, preserving decision order.

    Parameters
    ----------
    data
        Decision keys. Only the entity and time columns are read.
    events
        A second table containing one row per event version.
    entity, time
        Shared entity key and clock. The event time identifies an event
        within the entity. Use matching clock types across the two tables.
    column
        Numeric event value. A null or NaN in a revision withdraws the value
        but still occupies a position in the window.
    available_at
        Publication time of the version. For outcomes, use the label release
        time. If publication is immediate, pass the event time column itself.
    window
        Number of most recent distinct visible event times per entity.

    Returns
    -------
    polars.DataFrame
        Decision keys with count, mean and last nonmissing value in the
        window. Empty histories have zero count and null mean and last.

    Raises
    ------
    ValueError
        For missing keys, incompatible clocks, or ambiguous visible versions.

    Leak-safety
    -----------
    Both event and publication must be strictly earlier than the decision.
    Resolve revisions anew as they become visible. Later decisions and
    events cannot change a previous summary. No fitting or filling occurs.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    if not isinstance(data, pl.DataFrame) or not isinstance(events, pl.DataFrame):
        raise TypeError("Use Polars DataFrames for decisions and events")
    keys = [entity, time]
    names = [column + suffix for suffix in ("_count", "_mean", "_last")]
    if (
        len({entity, time, column}) != 3
        or available_at in (column, entity)
        or set(names).intersection(keys)
    ):
        raise ValueError("Use distinct keys and event values")
    required = {entity, time, available_at, column}
    if not set(keys).issubset(data.columns) or not required.issubset(events.columns):
        raise ValueError("Missing decision or event columns")
    if data.schema[entity] != events.schema[entity]:
        raise ValueError("Entity key types must match")
    if not (events.schema[column].is_numeric() or events.schema[column] == pl.Null):
        raise ValueError("The event value must be numeric")
    if data.schema[entity].is_nested() or data.schema[entity] == pl.Object:
        raise ValueError("Use scalar entity keys")
    decisions = _clock(data.select(keys), time)
    events = _clock(_clock(events, time), available_at)
    dtype = decisions.schema[time]
    if any(events.schema[k] != dtype for k in (time, available_at)):
        raise ValueError("Event, release and decision clocks must have matching types")
    for series in (
        data[entity],
        events[entity],
        decisions[time],
        events[time],
        events[available_at],
    ):
        if (
            series.null_count()
            or series.dtype.is_float()
            and not series.is_finite().all()
        ):
            raise ValueError("Keys and clocks must be finite and non-null")

    # Physical ticks preserve nanoseconds across Python iteration.
    def ticks(series: pl.Series) -> list[Any]:
        return (
            series.to_physical() if series.dtype.is_temporal() else series
        ).to_list()

    queries: dict[Any, list[tuple[Any, int]]] = defaultdict(list)
    for i, (key, at) in enumerate(
        zip(ticks(decisions[entity]), ticks(decisions[time]), strict=True)
    ):
        queries[key].append((at, i))
    updates: dict[Any, list[tuple[Any, Any, Any, int]]] = defaultdict(list)
    for i, (key, at, posted) in enumerate(
        zip(
            ticks(events[entity]),
            ticks(events[time]),
            ticks(events[available_at]),
            strict=True,
        )
    ):
        if key in queries:
            updates[key].append((max(at, posted), at, posted, i))

    counts = [0] * data.height
    means: list[float | None] = [None] * data.height
    last: list[float | None] = [None] * data.height
    values = events[column]
    for key, requests in queries.items():
        changes = sorted(updates[key])
        cursor = 0
        times: list[Any] = []
        current: list[float | None] = []
        for cutoff, row in sorted(requests):
            while cursor < len(changes) and changes[cursor][0] < cutoff:
                _, at, posted, index = changes[cursor]
                if cursor and changes[cursor - 1][1:3] == (at, posted):
                    raise ValueError(
                        "Duplicate event version for the same entity, time and release"
                    )
                cursor += 1
                if len(times) == window and at < times[0]:
                    continue
                pos = bisect_left(times, at)
                x = values[index]
                v = float(x) if x is not None and x == x else None
                if v is not None and not isfinite(v):
                    raise ValueError("An event value is infinite")
                if pos < len(times) and times[pos] == at:
                    current[pos] = v
                else:
                    times.insert(pos, at)
                    current.insert(pos, v)
                    if len(times) > window:
                        times.pop(0)
                        current.pop(0)
            valid = [v for v in current if v is not None]
            if valid:
                counts[row] = len(valid)
                means[row] = fsum(x / len(valid) for x in valid)
                last[row] = valid[-1]
    return data.select(keys).with_columns(
        pl.Series(names[0], counts, dtype=pl.Int64),
        pl.Series(names[1], means, dtype=pl.Float64),
        pl.Series(names[2], last, dtype=pl.Float64),
    )
