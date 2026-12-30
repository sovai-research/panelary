"""Resolve raw inputs once, before any statistics or model selection."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from datetime import time as midnight
from math import floor, isfinite
from typing import Any

import numpy as np
import polars as pl

_TEMPORAL = {"forecast", "impute", "detect", "monitor", "change", "stream"}
_PER_ROW = {"predict", "select", "features"}
_ENTITIES = {"id", "entity", "unique_id", "series_id", "item_id", "ticker", "symbol"}
_TIMES = {
    "time",
    "date",
    "datetime",
    "timestamp",
    "event_time",
    "t",
    "ts",
    "ds",
    "step",
}
_KNOWN = {"available_at", "known_at", "knowledge_time", "published_at"}


@dataclass(frozen=True)
class Prepared:
    """Visible observations with explicit keys, in the order used by the task."""

    frame: pl.DataFrame
    entity: str
    time: str
    columns: list[str]
    kind: str
    synthetic_entity: bool
    synthetic_time: bool
    available_at: str | None = None
    known_at: str | None = None


def _free(frame: pl.DataFrame, name: str) -> str:
    while name in frame:
        name = "_" + name
    return name


def _choose(names: list[str], role: str) -> str | None:
    if len(names) > 1:
        raise ValueError(f"Ambiguous {role} columns {names}. Pass {role}= explicitly.")
    return names[0] if names else None


def _from_pandas(data: Any) -> pl.DataFrame:
    if data.ndim == 1:
        data = data.to_frame(name=data.name if data.name is not None else "value")
    # Keep meaningful indices, especially an unnamed DatetimeIndex.
    if (
        data.index.nlevels > 1
        or data.index.name is not None
        or data.index.dtype.kind == "M"
    ):
        data = data.reset_index()
    if len(set(map(str, data.columns))) != len(data.columns):
        raise ValueError("DataFrame column names must be unique")
    try:
        return pl.from_pandas(data)
    except ImportError:
        # pandas nullable and string columns normally require optional pyarrow.
        return pl.DataFrame(
            {
                str(k): v.astype(object).where(v.notna(), None).tolist()
                for k, v in data.items()
            },
            strict=False,
        )


def _array(
    data: Any, task: str, kind: str | None, time_axis: int | None, as_of: Any
) -> tuple[pl.DataFrame, str, str | None, bool]:
    """Return values, input kind, optional group key and whether rows are steps."""
    try:
        values = np.asarray(data)
        if not isinstance(data, np.ndarray) and (
            values.dtype.kind in "US" or as_of is not None
        ):
            values = np.asarray(data, dtype=object)
    except ValueError as exc:
        raise ValueError("Expected rectangular data") from exc
    ndim = values.ndim
    if ndim not in (1, 2, 3) or not values.size:
        raise ValueError("Expected a nonempty 1-D, 2-D or 3-D array")
    if time_axis is not None and (
        isinstance(time_axis, bool)
        or not isinstance(time_axis, (int, np.integer))
        or not -ndim <= time_axis < ndim
    ):
        raise ValueError(f"time_axis must index a dimension of the {ndim}-D array")
    temporal = task in _TEMPORAL or time_axis is not None or ndim == 3
    if ndim == 1:
        if kind not in (None, "series", "table"):
            raise ValueError("A vector requires kind='series' or 'table'")
        temporal = (
            temporal
            or kind == "series"
            or (kind is None and task in {"auto", "features"})
        )
        kind = kind or ("series" if temporal else "matrix")
    elif ndim == 2:
        if kind == "tensor":
            raise ValueError("kind='tensor' requires a 3-D array")
        temporal = temporal or kind in {"series", "panel"}
        kind = kind or ("series" if time_axis is not None else "matrix")
    elif kind not in (None, "tensor", "panel"):
        raise ValueError("A 3-D array requires kind='tensor' or 'panel'")

    if kind == "table" and temporal:
        raise ValueError("Use kind='series' for ordered observations")
    if temporal and as_of is not None:
        # Slice before inferring types from Python sequences. Even the type of
        # an as-yet unobserved value must not influence a training snapshot.
        cutoff_expr(pl.Int64(), as_of)
        if isinstance(as_of, pl.Series):
            as_of = as_of.item()
        axis = time_axis if time_axis is not None else int(ndim == 3 or kind == "panel")
        mask = [slice(None)] * ndim
        mask[axis] = slice(max(0, floor(as_of) + 1))
        values = values[tuple(mask)]
        if not values.size:
            raise ValueError("No rows are visible at this cutoff")
    group = None
    if ndim == 3 or kind == "panel":
        # Tensor layout is (entity, time, channel). A panel matrix has one channel.
        values = np.moveaxis(values, 1 if time_axis is None else time_axis, 1)
        groups, steps = values.shape[:2]
        values = values.reshape(groups * steps, -1)
        kind = kind or "tensor"
        group = "entity"
        temporal = True
    elif ndim == 2 and time_axis is not None:
        values = np.moveaxis(values, time_axis, 0)
    if ndim == 1:
        values = values[:, None]
    width = values.shape[1]
    names = (
        ["value"]
        if ndim == 1 or (ndim == 2 and group)
        else [f"value_{i}" for i in range(width)]
    )
    frame = pl.DataFrame(
        values.tolist() if values.dtype == object else values,
        schema=names,
        orient="row",
        strict=False,
        infer_schema_length=None,
    )
    if group:
        frame = frame.with_columns(
            pl.Series(group, np.repeat(np.arange(groups), steps))
        )
    assert kind is not None
    return frame, kind, group, temporal


def _clock(frame: pl.DataFrame, key: str) -> pl.DataFrame:
    dtype = frame.schema[key]
    if dtype == pl.String:
        # Never order unparsed dates lexicographically or use locale-dependent formats.
        dates = frame[key]
        try:
            if dates.str.contains(r"^\d{4}-\d\d-\d\d$").all():
                return frame.with_columns(dates.str.to_date("%Y-%m-%d"))
            if dates.str.contains(r"^\d{4}-\d\d-\d\d[T ]").all():
                # The default parser truncates fractional seconds to microseconds.
                # Explicit nanosecond parsing can wrap dates beyond its range.
                if dates.str.contains(r"[.,]\d{10}").any():
                    raise ValueError("Clocks cannot be more precise than nanoseconds")
                parsed = dates.str.to_datetime(time_unit="us")
                if dates.str.contains(r"[.,]\d{7}").any():
                    precise = dates.str.to_datetime(time_unit="ns")
                    if not precise.cast(parsed.dtype).equals(parsed):
                        raise ValueError("Timestamp outside the nanosecond range")
                    parsed = precise
                return frame.with_columns(parsed)
        except pl.exceptions.PolarsError as exc:
            raise ValueError(f"Invalid calendar value in {key!r}") from exc
    if dtype not in (pl.Date, pl.Datetime) and not dtype.is_numeric():
        raise ValueError(f"{key!r} must contain numeric steps or ISO dates/timestamps")
    return frame


def _align_clocks(frame: pl.DataFrame, *names: str | None) -> pl.DataFrame:
    """Prevent mixed numeric or calendar comparisons from merging distinct ticks."""
    # A mixed float/integer comparison can otherwise admit the following
    # integer at large tick counts. Reject clocks that cannot be compared
    # losslessly as doubles without altering the native integer schema.
    keys = [name for name in names if name is not None]
    if any(frame.schema[k].is_float() for k in keys):
        for k in keys:
            dtype = frame.schema[k]
            if dtype.is_integer() and not frame[k].cast(pl.Float64).cast(
                dtype, strict=False
            ).equals(frame[k]):
                raise ValueError(
                    "Mixed clocks would lose precision. Use integer ticks throughout."
                )
    # Polars compares mixed timestamp units at the coarser precision.
    clocks = {
        name: frame.schema[name]
        for name in names
        if name is not None and frame.schema[name] in (pl.Date, pl.Datetime)
    }
    if len(set(clocks.values())) < 2:
        return frame
    stamps = [dt for dt in clocks.values() if isinstance(dt, pl.Datetime)]
    unit = min((dt.time_unit for dt in stamps), key=("ns", "us", "ms").index)
    zone = stamps[0].time_zone
    for dt in clocks.values():
        if bool(zone) != bool(isinstance(dt, pl.Datetime) and dt.time_zone):
            raise ValueError("The clocks must agree on time zone awareness")
    try:
        return frame.with_columns(
            pl.col(k).cast(pl.Datetime(unit, zone)) for k in clocks
        )
    except pl.exceptions.PolarsError as exc:
        raise ValueError("Timestamp outside the shared clock range") from exc


def cutoff_expr(dtype: pl.DataType, as_of: Any) -> pl.Expr:
    """Make an inclusive cutoff literal without casting a clock to lower precision."""
    if isinstance(as_of, pl.Series):
        # An internal forecast replay may have a nanosecond origin. Converting
        # that instant to Python datetime would silently truncate the cutoff.
        if len(as_of) != 1 or as_of.null_count():
            raise ValueError("An origin must contain one non-null clock value")
        if isinstance(as_of.dtype, pl.Datetime):
            if dtype not in (pl.Date, pl.Datetime):
                raise ValueError("as_of must match the date or timestamp clock")
            zone = dtype.time_zone if isinstance(dtype, pl.Datetime) else None
            if bool(zone) != bool(as_of.dtype.time_zone):
                raise ValueError(
                    "as_of and the time column must agree on time zone awareness"
                )
            origin = pl.lit(as_of).first()
            if zone:
                origin = origin.dt.convert_time_zone(zone)
            if isinstance(dtype, pl.Datetime):
                # Never round the observation down to the cutoff's coarser unit.
                units = ("ns", "us", "ms")
                if units.index(dtype.time_unit) < units.index(as_of.dtype.time_unit):
                    origin = origin.cast(dtype)
            return origin
        as_of = as_of.item()
    if isinstance(as_of, np.datetime64):
        as_of = str(as_of)
    elif isinstance(as_of, np.generic):
        as_of = as_of.item()
    if dtype.is_numeric():
        if (
            isinstance(as_of, bool)
            or not isinstance(as_of, (float, int))
            or not isfinite(as_of)
        ):
            raise ValueError("as_of must be a finite numeric step for a numeric clock")
        if dtype.is_float():
            if float(as_of) != as_of:
                raise ValueError(
                    "Cutoff would lose precision on a floating-point clock"
                )
            # A scalar literal can otherwise be rounded up to Float32.
            return pl.lit(float(as_of), dtype=pl.Float64)
        if dtype.is_integer() and isinstance(as_of, float) and as_of.is_integer():
            return pl.lit(int(as_of))
        return pl.lit(as_of)
    if isinstance(as_of, datetime) and getattr(as_of, "nanosecond", False):
        as_of = as_of.isoformat()
    if isinstance(as_of, str):
        if re.search(r"[.,]\d{7}", as_of):
            stamp = _clock(pl.DataFrame({"as_of": [as_of]}), "as_of")
            return cutoff_expr(dtype, stamp["as_of"])
        try:
            as_of = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("as_of must be an ISO date or timestamp") from exc
    if dtype not in (pl.Date, pl.Datetime) or not isinstance(as_of, date):
        raise ValueError("as_of must match the date or timestamp clock")
    if not isinstance(as_of, datetime):
        as_of = datetime.combine(as_of, midnight.min)
    zone = dtype.time_zone if isinstance(dtype, pl.Datetime) else None
    if bool(zone) != (as_of.tzinfo is not None):
        raise ValueError("as_of and the time column must agree on time zone awareness")
    literal = pl.lit(as_of)
    if zone:
        literal = literal.dt.convert_time_zone(zone)
    if isinstance(dtype, pl.Datetime) and dtype.time_unit == "ns":
        return literal.cast(dtype)
    return literal


def _visible(
    frame: pl.DataFrame,
    entity: str,
    time: str,
    available_at: str | None,
    as_of: Any,
    per_row: bool,
) -> pl.DataFrame:
    if available_at:
        if as_of is None and not per_row:
            raise ValueError("Pass as_of= to select the revision known at the cutoff")
        frame = _clock(frame, available_at)
        if as_of is not None:
            frame = frame.filter(
                pl.col(available_at) <= cutoff_expr(frame.schema[available_at], as_of)
            )
    frame = _clock(frame, time)
    if as_of is not None:
        frame = frame.filter(pl.col(time) <= cutoff_expr(frame.schema[time], as_of))
    if available_at:
        frame = _align_clocks(frame, time, available_at)
    if available_at and per_row:
        if frame.schema[available_at].is_numeric() != frame.schema[time].is_numeric():
            raise ValueError("available_at and time must use comparable clocks")
        frame = frame.filter(pl.col(available_at) <= pl.col(time))
    if not frame.height:
        raise ValueError("No rows are visible at this cutoff")
    keys = [entity, time] + ([available_at] if available_at else [])
    for key in keys:
        column = frame[key]
        if column.null_count() or (
            column.dtype.is_float() and not column.is_finite().all()
        ):
            raise ValueError(f"Missing or non-finite key in {key!r}")
    if frame.select(keys).is_duplicated().any():
        raise ValueError(
            "Duplicate observations. Use distinct entity=, time= and available_at= keys."
        )
    if available_at:
        frame = frame.filter(
            pl.col(available_at) == pl.col(available_at).max().over(entity, time)
        )
    return frame


def _records(data: Any) -> bool:
    return (
        isinstance(data, Sequence) and bool(len(data)) and isinstance(data[0], Mapping)
    )


def _training_rows(p: Prepared, target: str, as_of: Any) -> pl.DataFrame:
    """Use the estimator's exact decision, release and nonmissing-label checks."""
    from ._tabular import _training

    try:
        return _training(p, target, as_of)
    except ValueError as exc:
        # Retain the inspection API's empty-profile diagnostic.
        if p.known_at and str(exc).startswith("No "):
            raise ValueError(f"No labels are visible at this cutoff. {exc}") from exc
        raise


def _raw_frame(
    data: Any,
    *,
    task: str,
    entity: str | None = None,
    time: str | None = None,
    available_at: str | None = None,
    known_at: str | None = None,
    as_of: Any = None,
    kind: str | None = None,
    target: str | None = None,
    label: str | None = None,
) -> pl.DataFrame:
    """Infer raw Python features only after choosing the visible row positions.

    A single future string can turn a numeric column into text. Resolve the
    clocks on a key-only frame first, then gather the original Python values.
    Use the same resolver for revision ties, time zones and synthetic steps.
    """
    columnar = isinstance(data, Mapping)
    if as_of is None and target is None and task != "stream":
        if columnar:
            return pl.DataFrame(data, strict=False)
        return pl.from_dicts(list(data), infer_schema_length=None, strict=False)

    def is_column(value: Any) -> bool:
        return isinstance(value, (Sequence, np.ndarray, pl.Series)) and not isinstance(
            value, (str, bytes)
        )

    if columnar:
        names = set(data)
        sizes = {len(v) for v in data.values() if is_column(v)}
        if len(sizes) > 1:
            raise ValueError("All input columns must have the same length")
        size = next(iter(sizes), 1)
    else:
        size = len(data)
        names = set(data[0])
        if as_of is not None and any(row.keys() != names for row in data):
            # Sparse records can add *or omit* key fields in the future.
            # Establish visibility using shared clocks before inferring IDs.
            for explicit, aliases in ((time, _TIMES), (available_at, _KNOWN)):
                shared = set(data[0])
                for row in data:
                    shared.intersection_update(row)
                candidates = [
                    c
                    for c in shared
                    if c.lower() in aliases
                    and c != known_at
                    and not (task in _PER_ROW and c == "known_at")
                ]
                key = explicit or (candidates[0] if len(candidates) == 1 else None)
                if key is None or key not in shared:
                    continue
                clocks = _clock(
                    pl.DataFrame({"at": [row[key] for row in data]}, strict=False), "at"
                )
                eligible = clocks.select(
                    pl.col("at") <= cutoff_expr(clocks.schema["at"], as_of)
                ).to_series()
                data = [row for row, keep in zip(data, eligible, strict=True) if keep]
                if not data:
                    raise ValueError("No rows are visible at this cutoff")
            names = set(data[0])
            size = len(data)
        for row in data:
            names.intersection_update(row)

    def field(name: str) -> Any:
        return data[name] if columnar else [row.get(name) for row in data]

    keys = {c for c in (entity, time, available_at, known_at) if c is not None}
    keys.update(c for c in names if c.lower() in _ENTITIES | _KNOWN | _TIMES)
    if time is None and kind != "table" and not any(c.lower() in _TIMES for c in keys):
        # Datetime columns can also provide an unnamed clock.
        for name in names:
            if name not in keys and name not in (label, target):
                values = field(name)
                first = (
                    next((v for v in values if v is not None), None)
                    if is_column(values)
                    else values
                )
                if isinstance(first, (date, np.datetime64)):
                    keys.add(name)
    marker = "__row"
    while marker in keys or marker == target:
        marker = "_" + marker
    projection = {
        name: field(name)
        for name in sorted(keys)
        if (name in data if columnar else any(name in row for row in data))
    }
    if target is not None and target not in projection:
        if not (target in data if columnar else any(target in row for row in data)):
            raise ValueError(f"Unknown target column {target!r}")

        # The key pass needs presence only. An unreleased string label must
        # never coerce a numeric training target or turn NaN into text.
        def present(v: Any) -> bool | None:
            return (
                None
                if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))
                else True
            )

        labels = field(target)
        projection[target] = (
            [present(v) for v in labels] if is_column(labels) else present(labels)
        )
    projection[marker] = range(size)
    key_frame = pl.DataFrame(projection, strict=False)
    selected = prepare(
        key_frame,
        task=task,
        columns=marker,
        entity=entity,
        time=time,
        kind=kind,
        as_of=as_of,
        available_at=available_at,
        known_at=known_at,
    )
    visible = selected.frame
    if target is not None:
        if target not in key_frame:
            raise ValueError(f"Unknown target column {target!r}")
        visible = _training_rows(selected, target, as_of)
    hidden: set[int] = set()
    if label and selected.known_at and as_of is not None and label not in keys:
        released = selected.known_at
        cut = cutoff_expr(visible.schema[selected.time], as_of)
        known = (
            (pl.col(selected.time) < cut) & (pl.col(released) <= cut)
            if visible.schema[released] != pl.Null
            else pl.lit(False)
        )
        hidden = set(visible.filter(~known.fill_null(False))[marker].to_list())
    indices = visible[marker].sort().to_list()
    if not columnar:
        return pl.from_dicts(
            [
                {**data[i], label: None}
                if i in hidden and label in data[i]
                else data[i]
                for i in indices
            ],
            infer_schema_length=None,
            strict=False,
        )

    def take(values: Any) -> Any:
        if isinstance(values, (np.ndarray, pl.Series)):
            return values[indices]
        return [values[i] for i in indices] if is_column(values) else values

    values_by_name = {c: take(v) for c, v in data.items()}
    if hidden and label in values_by_name:
        raw = data[label]
        values_by_name[label] = [
            None if i in hidden else (raw[i] if is_column(raw) else raw)
            for i in indices
        ]
    return pl.DataFrame(values_by_name, strict=False)


def prepare(
    data: Any,
    *,
    task: str,
    entity: str | None = None,
    time: str | None = None,
    columns: str | Sequence[str] | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    known_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
    label: str | None = None,
) -> Prepared:
    """Prepare visible rows with an explicit entity and time for each observation.

    Parameters
    ----------
    data
        A series, matrix, tensor, table or PanelFrame. Time steps start at zero
        for ordered arrays. A tensor defaults to (entity, time, channel).
    task
        Temporal tasks read an ordinary matrix as (time, channel). Other
        tasks read (sample, feature) unless a time axis is supplied.
    entity, time, columns
        Key and value column overrides. Ambiguous keys require explicit names.
    as_of, available_at
        Inclusive observation cutoff and optional publication clock. For
        predict, select, features and stream, each row must also be known by its own
        time. A forecast snapshot uses the latest version known at as_of.
    known_at
        Label publication column, reserved for the supervised estimator.
        Distinct from the feature publication clock.
    time_axis
        Time dimension in an array.
    kind
        Explicit series, panel, table, matrix or tensor layout.

    Returns
    -------
    Prepared
        Named columns and visible rows. Temporal tasks sort by entity and
        time. Other tasks preserve input row order.
    """
    if kind not in (None, "series", "panel", "table", "matrix", "tensor"):
        raise ValueError("kind must be series, panel, table, matrix or tensor")
    temporal = task in _TEMPORAL
    array = False
    vector = False
    if isinstance(data, pl.Series):
        frame = data.rename(data.name or "value").to_frame()
        vector = True
    elif isinstance(data, pl.DataFrame):
        frame = data
    elif isinstance(data, pl.LazyFrame):
        frame = data.collect()
    elif isinstance(data, Mapping) or _records(data):
        frame = _raw_frame(
            data,
            task=task,
            entity=entity,
            time=time,
            kind=kind,
            as_of=as_of,
            available_at=available_at,
            known_at=known_at,
            label=label,
        )
    elif type(data).__module__.split(".")[0] == "pandas" and type(data).__name__ in (
        "DataFrame",
        "Series",
    ):
        frame = _from_pandas(data)
        vector = data.ndim == 1 and frame.width == 1
    elif isinstance(data, (np.ndarray, Sequence)) and not isinstance(
        data, (str, bytes)
    ):
        array = True
        if any(x is not None for x in (entity, time, available_at, known_at)):
            raise ValueError(
                "Use time_axis= and kind= for arrays, or pass a named table"
            )
        frame, kind, entity, temporal = _array(data, task, kind, time_axis, as_of)
    else:
        from nogpu.core.panel_frame import PanelFrame

        if not isinstance(data, PanelFrame):
            raise TypeError("Expected a series, array, table or PanelFrame")
        if entity not in (None, data.entity_col) or time not in (None, data.time_col):
            raise ValueError("Key overrides conflict with PanelFrame keys")
        entity, time = data.entity_col, data.time_col
        frame = data.collect()

    if not frame.height or not frame.width:
        raise ValueError("Data must contain rows and value columns")
    if not array:
        if time_axis is not None or kind in {"matrix", "tensor"}:
            raise ValueError(
                "Use time_axis=, kind='matrix' or kind='tensor' only on arrays"
            )
        for role, name in (
            ("entity", entity),
            ("time", time),
            ("available_at", available_at),
            ("known_at", known_at),
        ):
            if name is not None and (
                not isinstance(name, str) or not name or name not in frame
            ):
                raise ValueError(f"Unknown {role} column {name!r}")
        if kind == "table" and (temporal or time is not None):
            raise ValueError(
                "Use kind='series' or 'panel' with a temporal task or time key"
            )
        if not vector:
            if (
                task in _PER_ROW
                and known_at is None
                and available_at != "known_at"
                and "known_at" in frame
            ):
                known_at = "known_at"
            if available_at is None:
                available_at = _choose(
                    [
                        c
                        for c in frame.columns
                        if c.lower() in _KNOWN and c not in (time, entity, known_at)
                    ],
                    "available_at",
                )
            if time is None and kind != "table":
                clocks = [
                    c
                    for c, dt in frame.schema.items()
                    if c not in (available_at, entity, known_at)
                    and (c.lower() in _TIMES or dt in (pl.Date, pl.Datetime))
                ]
                time = _choose(clocks, "time")
                if time is None and entity and entity.lower() in _TIMES:
                    raise ValueError(
                        "Use distinct entity= and time= keys or kind='table'"
                    )
            if (
                entity is None
                and kind not in {"series", "table"}
                and (time or temporal or kind == "panel")
            ):
                entity = _choose(
                    [
                        c
                        for c in frame.columns
                        if c.lower() in _ENTITIES
                        and c not in (time, available_at, known_at)
                    ],
                    "entity",
                )
        if kind == "series" and entity is not None:
            raise ValueError("kind='series' conflicts with an entity key")
        if kind == "panel" and (entity is None or time is None):
            raise ValueError("A panel needs both entity= and time=")
        if entity and not time and temporal:
            raise ValueError("A temporal entity key needs a time= column")
        temporal = (
            temporal
            or time is not None
            or kind == "series"
            or (vector and kind is None and task in {"auto", "features"})
        )
        kind = kind or (
            "panel" if temporal and entity else "series" if temporal else "table"
        )

    keys = [c for c in (entity, time, available_at, known_at) if c is not None]
    if len(set(keys)) != len(keys):
        raise ValueError("entity, time, available_at and known_at must be distinct")
    if known_at and (task not in _PER_ROW or time is None):
        raise ValueError("known_at requires a supervised task with a time column")
    if available_at is not None and time is None:
        raise ValueError("available_at requires an explicit event time column")
    if not temporal and as_of is not None:
        raise ValueError("A table needs time= to apply as_of")
    synthetic_entity, synthetic_time = entity is None, time is None
    if synthetic_entity:
        entity = _free(frame, "entity")
        frame = (
            frame.with_columns(pl.lit(0).alias(entity))
            if temporal
            else frame.with_row_index(entity)
        )
    assert entity is not None
    if synthetic_time:
        time = _free(frame, "step")
        if temporal:
            step = pl.int_range(pl.len())
            frame = frame.with_columns(
                (step if synthetic_entity else step.over(entity)).alias(time)
            )
        else:
            frame = frame.with_columns(pl.lit(0).alias(time))
    assert time is not None and kind is not None
    if temporal or not synthetic_entity:
        frame = _visible(
            frame,
            entity,
            time,
            available_at,
            as_of,
            task in _PER_ROW or task == "stream",
        )
    if task in _TEMPORAL or task == "auto" and temporal:
        frame = frame.sort(entity, time)

    if known_at and frame.schema[known_at] != pl.Null:
        frame = _clock(frame, known_at)
        frame = _align_clocks(frame, time, known_at, available_at)
    excluded = {entity, time, available_at, known_at}
    if task == "stream":
        # A prefix can consist entirely of missing readings. Do not rely on a
        # later observation to infer a numeric column for that earlier prefix.
        frame = frame.with_columns(
            pl.col(name).cast(pl.Float64)
            for name, dtype in frame.schema.items()
            if name not in excluded and dtype == pl.Null
        )
    if columns is None:
        names = [
            name
            for name, dtype in frame.schema.items()
            if name not in excluded
            and (array or vector or name.lower() not in _ENTITIES | _KNOWN)
            and (task not in _TEMPORAL or dtype.is_numeric())
        ]
    else:
        names = [columns] if isinstance(columns, str) else list(columns)
    if not names:
        raise ValueError("No usable value columns found. Pass columns= explicitly.")
    if len(set(names)) != len(names) or excluded.intersection(names):
        raise ValueError("Value columns must be distinct from one another and the keys")
    for name in names:
        if name not in frame:
            raise ValueError(f"Unknown value column {name!r}")
        if task in _TEMPORAL and not frame.schema[name].is_numeric():
            raise ValueError(f"Temporal value column {name!r} must be numeric")
    return Prepared(
        frame,
        entity,
        time,
        names,
        kind,
        synthetic_entity,
        synthetic_time,
        available_at,
        known_at,
    )


def _summary(column: pl.Series) -> dict[str, Any]:
    """Visible, finite values only. Never expose individual labels or categories."""
    profile: dict[str, Any] = {"missing": column.null_count()}
    if column.dtype.is_numeric():
        values = column.cast(pl.Float64).drop_nulls()
        values = values.filter(values.is_finite())
        profile["missing"] = len(column) - len(values)
        for key, stat in (
            ("mean", values.mean()),
            ("std", values.std(ddof=0)),
            ("min", values.min()),
            ("max", values.max()),
        ):
            profile[key] = (
                stat if isinstance(stat, (int, float)) and isfinite(stat) else None
            )
    else:
        values = column.drop_nulls()
    profile["distinct"] = values.n_unique()
    return profile


def inspect(
    data: Any, *, task: str = "auto", target: str | None = None, **kwargs: Any
) -> dict[str, Any]:
    """Describe the observations available for one training decision.

    Parameters
    ----------
    data
        Input to inspect. Use the training fold only, or give its inclusive
        as_of cutoff. Repeat per fold. Without a cutoff all rows are used
        except unlabelled query rows for supervised tasks with a target.
    task
        Model task. For example, a matrix holds channels over time for
        forecast and independent samples for cluster.
    target
        Supervised outcome to omit from all feature statistics. For predict
        and select, only rows eligible to train the model are summarised.
    **kwargs
        The same keys, column selection, time axis, cutoff and publication
        clock as prepare.

    Returns
    -------
    dict
        JSON-safe shape, key choices and summaries over visible features.
        Missing counts include non-finite numeric values.

    Examples
    --------
    >>> inspect([2, 4, 100], as_of=1)["profile"]["value"]["mean"]
    3.0
    """
    return _describe(*_inspection(data, task, target, kwargs))


def _inspection(
    data: Any, task: str, target: str | None, kwargs: dict[str, Any]
) -> tuple[Prepared, pl.DataFrame, list[str]]:
    """Resolve the same training rows for inspection and extended profiling."""
    supervised = target is not None and task in ("predict", "select")
    if supervised and (isinstance(data, Mapping) or _records(data)):
        data = _raw_frame(
            data,
            task=task,
            target=target,
            **{k: v for k, v in kwargs.items() if k not in ("columns", "time_axis")},
        )
    prepared = prepare(data, task=task, **kwargs)
    frame = prepared.frame
    if target is not None and target not in frame:
        raise ValueError(f"Unknown target column {target!r}")
    if supervised and target is not None:
        frame = _training_rows(prepared, target, kwargs.get("as_of"))
    elif prepared.known_at:
        # Keep query rows in prepare(). The training profile is narrower:
        # labels must already have been released at the evaluation cutoff.
        release = prepared.known_at
        if kwargs.get("as_of") is None:
            raise ValueError("Pass as_of= to inspect training rows with known_at=")
        if frame.schema[release] == pl.Null:
            raise ValueError("No labels are visible at this cutoff")
        frame = frame.filter(
            pl.col(release) <= cutoff_expr(frame.schema[release], kwargs["as_of"])
        )
        if not frame.height:
            raise ValueError("No labels are visible at this cutoff")
    hidden = {"target", "label"} if task not in _TEMPORAL else set()
    if task in _PER_ROW:
        hidden.add("y")
    names = [c for c in prepared.columns if c != target and c.lower() not in hidden]
    return prepared, frame, names


def _describe(
    prepared: Prepared, frame: pl.DataFrame, names: list[str]
) -> dict[str, Any]:
    """Summarise an eligible view without fitting on prediction rows."""
    schema = frame.schema
    lengths = (
        frame[prepared.entity].value_counts(name=_free(frame, "count")).to_series(1)
    )
    return {
        "kind": prepared.kind,
        "rows": frame.height,
        "entities": len(lengths),
        "min_length": lengths.min(),
        "max_length": lengths.max(),
        "entity": prepared.entity,
        "time": prepared.time,
        "available_at": prepared.available_at,
        "synthetic_entity": prepared.synthetic_entity,
        "synthetic_time": prepared.synthetic_time,
        "columns": names,
        "dtypes": {
            name: str(
                schema[name].base_type()
                if schema[name] == pl.Enum or schema[name].is_nested()
                else schema[name]
            )
            for name in names
        },
        "profile": {name: _summary(frame[name]) for name in names},
    }


describe = inspect
