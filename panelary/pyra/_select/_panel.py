"""The column ranking on a panel, all entities pooled."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polars as pl

from panelary._internal._meter import billed
from panelary.pyra._frame import read_panel, values
from panelary.pyra._select._model import PyraSelect

if TYPE_CHECKING:
    from panelary.pyra._frame import Panel


@billed("PyraSelect")
def select(
    data: Panel,
    *,
    target: str,
    k: int = 10,
    columns: str | Sequence[str] | None = None,
    classification: bool | None = None,
    class_weight: str | None = None,
    interaction_order: int | None = None,
    screen_size: int | None = None,
    entity: str | None = None,
    time: str | None = None,
) -> list[str]:
    """Name the ``k`` columns that help most to predict ``target``.

    The rows of all entities are ranked together by :class:`PyraSelect`.

    Parameters
    ----------
    data : PanelFrame, polars.DataFrame or polars.LazyFrame
        A long panel: one row per entity and time. **Training rows only.**
    target : str
        The column to predict. Rows where it is missing are left out.
    k : int, default 10
        How many columns to choose.
    columns : str or sequence of str, optional
        The candidates. Default: every numeric column but the keys and the target,
        so name them yourself if the panel holds other columns from the future.
    classification : bool, optional
        Whether the target holds classes. By default, text and true/false targets
        do and decimal targets do not. For whole numbers you have to say.
    class_weight, interaction_order, screen_size : optional
        See :class:`PyraSelect`.
    entity, time : str, optional
        The key columns, when ``data`` is a bare polars frame.

    Returns
    -------
    list of str
        The chosen columns, best first. Constant columns are never chosen, so
        there can be fewer than ``k``.

    Raises
    ------
    ValueError
        If ``k`` exceeds the number of candidates, the target is constant, holds
        whole numbers without ``classification``, or is among the candidates.

    Leak-safety
    -----------
    **Supervised, and fit on exactly the rows passed in.** Under cross-validation,
    call it on the training rows of every fold. A choice made once on the whole
    panel has already seen the test rows. Every candidate must be known at the
    time of its row, which this function cannot check.

    See Also
    --------
    panelary.select : :func:`~panelary.select.mrmr` and other selectors.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import panelary as pn
    >>> x = np.random.default_rng(0).normal(size=(600, 4))
    >>> df = pl.DataFrame(x, schema=["size", "value", "speed", "noise"])
    >>> df = df.with_columns(
    ...     stock=pl.Series(["A"] * 300 + ["B"] * 300),
    ...     day=pl.Series(list(range(300)) * 2),
    ...     up=pl.col("value") - pl.col("speed").abs() > -0.5,
    ... )
    >>> train = df.filter(pl.col("day") < 200)
    >>> pn.pyra.select(train, target="up", k=2, entity="stock", time="day")
    ['value', 'speed']
    """
    model = PyraSelect(
        k,
        classification=classification,
        class_weight=class_weight,
        interaction_order=interaction_order,
        screen_size=screen_size,
    )
    frame, ent, tim, names = read_panel(data, columns, entity, time)
    if target not in frame.columns:
        raise ValueError(f"The target {target!r} is not a column of the panel")
    if target in (ent, tim):
        raise ValueError("The target must differ from the entity and time columns")
    if columns is None:
        names = [c for c in names if c != target]
        if not names:
            raise ValueError("No numeric column is left next to the target")
    elif target in names:
        raise ValueError(f"The target {target!r} cannot be a candidate as well")
    schema = frame.schema
    wrong = [
        c for c in names if not (schema[c].is_numeric() or schema[c] == pl.Boolean)
    ]
    if wrong:
        raise ValueError(f"Columns are not numeric: {wrong}")
    if k > len(names):
        raise ValueError(f"`k`={k} exceeds the number of candidates ({len(names)})")
    y = pl.col(target)
    kind = schema[target]
    if kind.is_float() or kind.is_decimal():
        y = y.cast(pl.Float64).fill_nan(None)
    elif kind in (pl.Categorical, pl.Enum):
        y = y.cast(pl.String)
    elif not (kind.is_integer() or kind in (pl.Boolean, pl.String)):
        raise ValueError(f"Cannot predict a target of type {kind}")
    frame = frame.with_columns(y).drop_nulls(target)
    if frame.is_empty():
        raise ValueError(f"No row has a value for the target {target!r}")
    model.fit(values(frame, names), frame[target].to_numpy())
    return [names[j] for j in model.indices_]
