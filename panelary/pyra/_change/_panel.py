"""The change model on a panel, one entity at a time."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from panelary._internal._meter import billed
from panelary.pyra._change._model import MIN_ROWS, PyraChange
from panelary.pyra._frame import read_panel, values

if TYPE_CHECKING:
    from panelary.pyra._frame import Panel


@billed("PyraChange")
def change(
    data: Panel,
    *,
    columns: str | Sequence[str] | None = None,
    dependence: bool = False,
    entity: str | None = None,
    time: str | None = None,
) -> pl.DataFrame:
    """List the times at which each entity's history changes.

    Every entity is split on its own by :class:`PyraChange`, with ``columns``
    taken together as the channels of one recording.

    Parameters
    ----------
    data : PanelFrame, polars.DataFrame or polars.LazyFrame
        A long panel: one row per entity and time.
    columns : str or sequence of str, optional
        The channels. Default: every numeric column but the keys.
    dependence : bool, default False
        Also look for flips in how the channels move together. See
        :class:`PyraChange`.
    entity, time : str, optional
        The key columns, when ``data`` is a bare polars frame.

    Returns
    -------
    polars.DataFrame
        One row per change, sorted by entity and time: the entity, the time of
        the first row of the new segment, and ``strength``. An entity without a
        change has no row. Compare strengths within one entity only.

    Raises
    ------
    ValueError
        If an entity has a missing value or fewer than 16 rows, or the keys are
        missing or not unique.

    Leak-safety
    -----------
    **Not point in time.** Every row of an entity helps to place each of its
    changes, the later rows too. Use the answer to study the past, never as a
    feature or an alert. :func:`~panelary.pyra.monitor` is the one to use
    live. Entities never see each other.

    Notes
    -----
    Rows count as evenly spaced: gaps between times are not seen.

    With a **single** column that moves from row to row, the model compares
    rhythm and shape and can miss a plain shift in level, however large. Add a
    second column, such as the absolute value, to see level and spread as well.
    With many columns their evidence is averaged: pass those that should show the
    change.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import panelary as pn
    >>> rng = np.random.default_rng(0)
    >>> df = pl.DataFrame(
    ...     {
    ...         "machine": ["A"] * 1000 + ["B"] * 1000,
    ...         "minute": list(range(1000)) * 2,
    ...         "heat": rng.normal(size=2000),
    ...         "load": rng.normal(size=2000),
    ...     }
    ... )
    >>> hot = (pl.col("machine") == "A") & (pl.col("minute") >= 600)
    >>> df = df.with_columns(pl.col("heat") + 5 * hot)
    >>> changes = pn.pyra.change(df, entity="machine", time="minute")
    >>> changes.select("machine", "minute").rows()
    [('A', 600)]
    """
    frame, ent, tim, names = read_panel(data, columns, entity, time)
    if "strength" in (ent, tim):
        raise ValueError("The result has a `strength` column: rename that key")
    wrong = [c for c in names if not frame.schema[c].is_numeric()]
    if wrong:
        raise ValueError(f"Columns are not numeric: {wrong}")
    parts = frame.partition_by(ent, maintain_order=True)
    short = [part[ent][0] for part in parts if part.height < MIN_ROWS]
    if short:
        raise ValueError(
            f"{len(short)} of {len(parts)} entities have fewer than {MIN_ROWS} rows, "
            f"such as {short[0]!r}. Leave them out."
        )
    rows = []
    for part in parts:
        x = values(part, names)
        if not np.isfinite(x).all():
            raise ValueError(
                f"Entity {part[ent][0]!r} has missing or infinite values. Fill them "
                "first, for example with `pn.pyra.impute`."
            )
        model = PyraChange(dependence=dependence).fit(x)
        rows.append(
            part[model.changes_]
            .select(ent, tim)
            .with_columns(pl.Series("strength", model.strength_, pl.Float64))
        )
    return pl.concat(rows)
