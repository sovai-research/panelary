"""The two models on a panel, one entity at a time."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from panelary._internal._meter import billed
from panelary.pyra._detect._live import MIN_HISTORY, PyraMonitor
from panelary.pyra._detect._offline import MIN_ROWS, PyraDetect
from panelary.pyra._frame import like, read_panel, values

if TYPE_CHECKING:
    from panelary.pyra._frame import Panel


@billed("PyraDetect")
def detect(
    data: Panel,
    *,
    columns: str | Sequence[str] | None = None,
    normal: int | date | None = None,
    entity: str | None = None,
    time: str | None = None,
) -> Panel:
    """Score how odd each row of a finished panel is, entity by entity.

    Parameters
    ----------
    data : PanelFrame, polars.DataFrame or polars.LazyFrame
        A panel with one row per entity and time.
    columns : str or sequence of str, optional
        The columns to look at. Default: every numeric column but the keys.
        With several, the oddest one sets the score of the row.
    normal : int, date or datetime, optional
        The stretch at the start of each entity that is known to be normal.
        A whole number means that many first rows, also when the time column
        holds numbers. A date means every row up to and including it. Without
        ``normal`` each entity is compared with itself, which is much weaker.
    entity, time : str, optional
        The key columns, for a bare polars frame.

    Returns
    -------
    PanelFrame, polars.DataFrame or polars.LazyFrame
        The panel, sorted by entity and time, in the container that came in,
        with a new column ``anomaly_score``. Higher is odder. Scores rank the
        rows of one entity; between entities they are only roughly comparable.
        An entity with fewer than 40 rows, or fewer than 40 normal rows, gets
        null and a warning.

    Notes
    -----
    **Leak-safety.** Offline only. Each score reads the entity's whole
    recording, later rows included. Never use ``anomaly_score`` as a feature for
    forecasting. For decisions as rows arrive use :func:`~panelary.pyra.monitor`.
    Entities never affect each other.

    See Also
    --------
    PyraDetect : the model, with :meth:`~PyraDetect.explain` for one score.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import panelary as pn
    >>> rng = np.random.default_rng(0)
    >>> df = pl.DataFrame({
    ...     "machine": ["A"] * 300 + ["B"] * 300,
    ...     "hour": list(range(300)) * 2,
    ...     "load": np.sin(np.arange(600) / 5) + rng.normal(0, 0.1, 600),
    ... })
    >>> df[510, "load"] = 4.0                          # machine B, hour 210
    >>> out = pn.pyra.detect(df, normal=150, entity="machine", time="hour")
    >>> out.sort("anomaly_score", descending=True).row(0)[:2]
    ('B', 210)
    """
    frame, ent, tim, names = read_panel(data, columns, entity, time)
    _free(frame, "anomaly_score")
    x = _complete(frame, names)
    if normal is not None:
        _check_start("normal", normal, MIN_ROWS)
    score = np.full(len(x), np.nan)
    skipped = []
    for label, rows, known in _entities(frame, ent, tim, normal):
        if rows.stop - rows.start < MIN_ROWS or (
            normal is not None and known < MIN_ROWS
        ):
            skipped.append(label)
            continue
        model = PyraDetect()
        if normal is not None:
            model.fit(x[rows][:known])
        score[rows] = model.score_offline(x[rows])
    _report(skipped, frame[ent].n_unique(), "score")
    out = frame.with_columns(pl.Series("anomaly_score", score, nan_to_null=True))
    return like(data, out, ent, tim)


@billed("PyraMonitor")
def monitor(
    data: Panel,
    *,
    columns: str | Sequence[str] | None = None,
    history: int | date = 200,
    anomaly: bool = False,
    entity: str | None = None,
    time: str | None = None,
) -> Panel:
    """Raise an alarm when an entity's behaviour changes, from the past only.

    Parameters
    ----------
    data : PanelFrame, polars.DataFrame or polars.LazyFrame
        A panel with one row per entity and time.
    columns : str or sequence of str, optional
        The columns to watch, together, as one stream per entity. Default:
        every numeric column but the keys.
    history : int, date or datetime, default 200
        The first stretch of each entity, to learn its usual behaviour from. A
        whole number means that many first rows, also when the time column
        holds numbers. A date means every row up to and including it. At least
        32 rows. The default is a starting point, not a tuned value.
    anomaly : bool, default False
        Also flag single odd readings.
    entity, time : str, optional
        The key columns, for a bare polars frame.

    Returns
    -------
    PanelFrame, polars.DataFrame or polars.LazyFrame
        The panel, sorted by entity and time, in the container that came in,
        with these new columns:

        ``alarm``
            True on the row at which a change is called.
        ``alarm_score``
            Strength of the evidence at this row. Above 1 is beyond the limit.
        ``regime``
            Number of the current state, from 0, separate for each entity. It
            is updated some rows after an alarm.
        ``anomaly``, ``anomaly_score``
            Only with ``anomaly=True``: whether this single reading is odd, and
            how odd.

        They are null in the history rows, where nothing is watched yet. An
        entity without enough history is null throughout, with a warning.

    Notes
    -----
    **Leak-safety.** Point in time. Each output uses the entity's rows up to and
    including its own. Add new rows at the end and run again: the earlier
    outputs stay as they were, as long as the first rows and ``history`` do.
    Entities never affect each other.

    See Also
    --------
    PyraMonitor : the same model for a live stream, fed as rows arrive.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import panelary as pn
    >>> df = pl.DataFrame({
    ...     "machine": ["A"] * 600 + ["B"] * 600,
    ...     "hour": list(range(600)) * 2,
    ...     "load": np.random.default_rng(1).normal(size=1200),
    ... }).with_columns(
    ...     load=pl.col("load")
    ...     + 4 * ((pl.col("machine") == "B") & (pl.col("hour") >= 450))
    ... )
    >>> out = pn.pyra.monitor(df, history=200, entity="machine", time="hour")
    >>> alarms = out.filter("alarm")
    >>> alarms["machine"].to_list(), 450 <= alarms["hour"][0] < 470
    (['B'], True)
    """
    frame, ent, tim, names = read_panel(data, columns, entity, time)
    kinds: dict[str, type] = {"alarm": bool, "alarm_score": float, "regime": np.int64}
    if anomaly:
        kinds |= {"anomaly": bool, "anomaly_score": float}
    _free(frame, *kinds)
    x = _complete(frame, names)
    _check_start("history", history, MIN_HISTORY)
    found: dict[str, np.ndarray] = {
        k: np.zeros(len(x), kind) for k, kind in kinds.items()
    }
    watched = np.zeros(len(x), bool)
    skipped = []
    for label, rows, known in _entities(frame, ent, tim, history):
        live = slice(rows.start + known, rows.stop)
        if known < MIN_HISTORY or live.start == live.stop:
            skipped.append(label)
            continue
        model = PyraMonitor().fit(x[rows.start : live.start], anomaly=anomaly)
        out = model.update(x[live])
        for k in kinds:
            found[k][live] = out[k]
        watched[live] = True
    _report(skipped, frame[ent].n_unique(), "alarm")
    seen = pl.lit(pl.Series(watched))
    full = frame.with_columns(
        pl.when(seen).then(pl.lit(pl.Series(v))).alias(k) for k, v in found.items()
    )
    return like(data, full, ent, tim)


def _entities(
    frame: pl.DataFrame, ent: str, tim: str, start: int | date | None
) -> Iterator[tuple[Any, slice, int]]:
    """Each entity's name, its rows, and how many of them are its start.

    That number is 0 if the entity is shorter than the start asked for.
    """
    first, dated = 0, None
    if isinstance(start, date):
        clock = pl.col(tim)
        if not frame.schema[tim].is_temporal():
            raise TypeError(f"`{tim}` holds no dates. Pass a number of rows instead.")
        if not isinstance(start, datetime) and frame.schema[tim] == pl.Datetime:
            clock = clock.dt.date()  # a plain date takes in the whole day
        dated = frame.select(clock <= start).to_series().to_numpy()
    elif start is not None:
        first = int(start)
    at = 0
    for label, size in frame.group_by(ent, maintain_order=True).len().iter_rows():
        rows = slice(at, at + size)
        known = first if dated is None else int(dated[rows].sum())
        yield label, rows, known if known <= size else 0
        at += size


def _check_start(name: str, start: Any, least: int) -> None:
    if isinstance(start, date):
        return
    if isinstance(start, bool) or not isinstance(start, (int, np.integer)):
        raise TypeError(
            f"`{name}` is a number of rows or a date, not {type(start).__name__}"
        )
    if start < least:
        raise ValueError(f"`{name}` must be at least {least} rows, got {start}")


def _free(frame: pl.DataFrame, *new: str) -> None:
    taken = [c for c in new if c in frame.columns]
    if taken:
        raise ValueError(f"The panel already has {taken}. Rename or drop them first.")


def _complete(frame: pl.DataFrame, names: Sequence[str]) -> np.ndarray:
    x: np.ndarray = values(frame, names)
    holes = (~np.isfinite(x)).sum(0)
    if holes.any():
        found = {c: int(n) for c, n in zip(names, holes, strict=True) if n}
        raise ValueError(
            f"Missing or infinite values per column: {found}. "
            "Fill them first, for example with pn.pyra.impute."
        )
    return x


def _report(skipped: Sequence[Any], total: int, what: str) -> None:
    if not skipped:
        return
    if len(skipped) == total:
        raise ValueError(
            "No entity has enough rows. Ask for a shorter first stretch, or check "
            "the entity column."
        )
    some = ", ".join(repr(e) for e in skipped[:5]) + (", ..." if skipped[5:] else "")
    warnings.warn(
        f"{len(skipped)} of {total} entities have too few rows and get no {what}: "
        f"{some}",
        stacklevel=4,  # one for `billed`
    )
