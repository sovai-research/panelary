"""One point per entity of a panel."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from panelary._internal._meter import billed
from panelary.pyra._frame import read_panel, values
from panelary.pyra._map._model import PyraMap

if TYPE_CHECKING:
    from panelary.pyra._frame import Panel


@billed("PyraMap")
def map(
    data: Panel,
    *,
    columns: str | Sequence[str] | None = None,
    at: Any = None,
    scale: bool = True,
    preset: str = "fast-s",
    n_neighbors: int = 15,
    random_state: int = 0,
    entity: str | None = None,
    time: str | None = None,
) -> pl.DataFrame:
    """Map the entities of a panel: one point each, similar entities close together.

    Each entity is described by its last row at or before ``at``.

    Parameters
    ----------
    data : PanelFrame, polars.DataFrame or polars.LazyFrame
        A long panel, one row per entity and time.
    columns : str or sequence of str, optional
        The columns to compare entities on, at least two. Default: every numeric
        column but the keys.
    at : optional
        The date (or time step) of the map, in the type of the time column.
        Default: each entity's last row. Entities that start later are left out.
    scale : bool, default True
        Give every column the same spread first. Set it to ``False`` when the
        columns share one unit and the wider ones should count for more.
    preset, n_neighbors, random_state
        As in :class:`PyraMap`.
    entity, time : str, optional
        The key columns, when ``data`` is a bare Polars frame.

    Returns
    -------
    polars.DataFrame
        One row per entity: its key, the time of the row that was used, and the
        coordinates ``map_0`` and ``map_1``.

    Notes
    -----
    **Leak-safety.** Point in time as of ``at``: rows after it are never read, so
    changing or adding them leaves the map as it was. With ``at=None`` the map
    knows the whole panel. All entities on the map are placed together, so adding
    one entity can move the others. Two dates give two separate maps whose
    coordinates cannot be compared. To follow entities over time, fit
    :class:`PyraMap` on one date and place the others with its ``transform``.

    To map every row instead, pass the values as a matrix to :class:`PyraMap`.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import panelary as pn
    >>> rng = np.random.default_rng(0)
    >>> kind = np.repeat(rng.integers(0, 3, 60), 4)
    >>> panel = pl.DataFrame({
    ...     "firm": np.repeat(np.arange(60), 4),
    ...     "year": np.tile(np.arange(2020, 2024), 60),
    ...     "growth": kind + rng.normal(size=240) / 5,
    ...     "margin": (kind == 1) * 50 + rng.normal(size=240),
    ...     "debt": (kind == 2) * 900 + rng.normal(size=240) * 20,
    ... })
    >>> xy = pn.pyra.map(panel, at=2022, entity="firm", time="year")
    >>> xy.columns
    ['firm', 'year', 'map_0', 'map_1']
    >>> xy.height, xy["year"].unique().to_list()
    (60, [2022])
    """
    frame, ent, tim, names = read_panel(data, columns, entity, time)
    if at is not None:
        frame = frame.filter(pl.col(tim) <= pl.lit(at))
    last = frame.unique(subset=ent, keep="last", maintain_order=True)
    if last.height < 5:
        raise ValueError(
            f"A map has one point per entity and needs at least 5, got {last.height}"
            + ("" if at is None else f" with a row at or before {at}")
            + ". To map every row, pass a matrix to PyraMap"
        )
    x = values(last, names)
    gaps = {
        c: int(n) for c, n in zip(names, (~np.isfinite(x)).sum(0), strict=True) if n
    }
    if gaps:
        raise ValueError(
            f"Missing or infinite values in the rows to map (entities per column: {gaps}). "
            "Fill them first, for example with pn.pyra.impute"
        )
    spread = x.std(0)
    varies = spread > 1e-9 * np.abs(x).max(0)
    if varies.sum() < 2:
        raise ValueError(
            "A map needs at least 2 columns that differ between entities, got "
            f"{[c for c, v in zip(names, varies, strict=True) if v]}"
        )
    if scale:
        x = ((x - x.mean(0)) / np.where(varies, spread, 1.0))[:, varies]
    model = PyraMap(preset, n_neighbors=n_neighbors, random_state=random_state)
    xy = model.fit_transform(x)
    return last.select(ent, tim).with_columns(map_0=xy[:, 0], map_1=xy[:, 1])
