"""How every Pyra function takes a panel in and hands one back."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import polars as pl

from panelary._internal._meter import note_size
from panelary.core.panel_frame import PanelFrame, as_panel

if TYPE_CHECKING:
    from typing import TypeAlias

    #: What every ``pyra_*`` function accepts.
    Panel: TypeAlias = "PanelFrame | pl.DataFrame | pl.LazyFrame"


def read_panel(
    data: Panel,
    columns: str | Sequence[str] | None,
    entity: str | None,
    time: str | None,
) -> tuple[pl.DataFrame, str, str, list[str]]:
    """Collect ``data`` and name its keys and value columns.

    Rows come back sorted by entity and time. The two keys must be complete and
    together unique. ``columns=None`` means every numeric column but the keys.
    """
    panel = as_panel(data, entity, time)
    ent, tim = panel.entity_col, panel.time_col
    frame = panel.lazy().collect()
    if columns is None:
        names = [
            c
            for c in frame.columns
            if c not in (ent, tim) and frame[c].dtype.is_numeric()
        ]
    else:
        names = [columns] if isinstance(columns, str) else list(columns)
    if not names:
        raise ValueError("No numeric value column found. Pass `columns=`.")
    missing = [c for c in names if c not in frame.columns]
    if missing:
        raise ValueError(f"Columns not in the panel: {missing}")
    if len({ent, tim, *names}) != len(names) + 2:
        raise ValueError("Value columns must be distinct, and differ from the keys")
    keys = frame.select(ent, tim)
    if frame.height == 0:
        raise ValueError("The panel has no rows")
    if sum(keys.null_count().row(0)):
        raise ValueError("Entity and time must not be missing")
    if keys.is_duplicated().any():
        raise ValueError("Each entity needs at most one row per time")
    note_size(frame.height, len(names))
    return frame.sort(ent, tim), ent, tim, names


def values(frame: pl.DataFrame, columns: Sequence[str]) -> Any:
    """``columns`` as a float64 matrix, with nulls as NaN."""
    return frame.select(pl.col(list(columns)).cast(pl.Float64)).to_numpy()


def like(data: Panel, out: pl.DataFrame, entity: str, time: str) -> Panel:
    """``out`` in the container the caller passed in."""
    if isinstance(data, PanelFrame):
        return PanelFrame(out, entity=entity, time=time, validate=False)
    if isinstance(data, pl.LazyFrame):
        return out.lazy()
    return out
