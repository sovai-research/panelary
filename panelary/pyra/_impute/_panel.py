"""PyraImpute on a panel, one entity at a time."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from panelary._internal._meter import billed
from panelary.pyra._frame import like, read_panel, values
from panelary.pyra._impute._model import READINGS, PyraImpute, check_warmup

if TYPE_CHECKING:
    from panelary.pyra._frame import Panel


@billed("PyraImpute")
def impute(
    data: Panel,
    *,
    columns: str | Sequence[str] | None = None,
    warmup: int | None = None,
    preset: str = "fast",
    season: Sequence[int] | None = (24, 168),
    entity: str | None = None,
    time: str | None = None,
) -> Panel:
    """Fill gaps in a panel from the past only, one entity at a time.

    For each entity a :class:`PyraImpute` learns from the first ``warmup`` rows
    and fills the gaps in the rows after them. It uses the entity's other value
    columns in the same row, how the column has recently differed from them, and
    its daily and weekly pattern.

    Parameters
    ----------
    data : PanelFrame, polars.DataFrame or polars.LazyFrame
        One row per entity and time. Null and NaN both count as missing.
    columns : str or sequence of str, optional
        Columns to fill. They also serve as evidence for each other. Default:
        every numeric column but the keys.
    warmup : int, optional
        Rows of each entity to learn from, default 200 (500 for
        ``preset="balanced"``). **Gaps in these rows stay empty.** A number of
        rows and not a share, because a share would move when rows are added.
    preset : {"fast", "balanced"}, default "fast"
        See :class:`PyraImpute`.
    season : sequence of int or None, default (24, 168)
        Cycle lengths to look for, in rows. See :class:`PyraImpute`.
    entity, time : str, optional
        Panel keys, if ``data`` is a plain Polars frame. Default: its first and
        second column.

    Returns
    -------
    PanelFrame, polars.DataFrame or polars.LazyFrame
        The panel in the container it came in, sorted by entity and time. Readings
        are unchanged. Integer columns become ``Float64``.

    Raises
    ------
    ValueError
        If there are gaps but no entity has more rows than the warm-up, or if a
        value is infinite, a column is not numeric or a key is missing or double.

    Warns
    -----
    UserWarning
        If gaps stay empty for another reason than the warm-up of an entity that
        does go on after it: the entity is too short, or a column has fewer than
        20 readings, or only one value, in the warm-up.

    Leak-safety
    -----------
    Point in time, and entities never see each other. A fill uses rows of its own
    entity up to its own time, and it is final: adding, removing or changing later
    rows leaves it the same to the last bit. That is also why gaps in the warm-up
    stay empty: the model was fitted on all of those rows.

    See Also
    --------
    PyraImpute : the same model on a matrix. Use it on a wide table, with one
        column per entity and variable, to let entities help each other.

    Examples
    --------
    >>> import numpy as np
    >>> import polars as pl
    >>> import panelary as pn
    >>> rng = np.random.default_rng(0)
    >>> common = rng.normal(size=300)
    >>> df = pl.DataFrame(
    ...     {
    ...         "sensor": "A",
    ...         "hour": range(300),
    ...         "inside": 20 + common,
    ...         "outside": 10 + 2 * common + 0.01 * rng.normal(size=300),
    ...     }
    ... )
    >>> gappy = df.with_columns(
    ...     pl.when(pl.col("hour") != 250).then(pl.col("inside")).alias("inside")
    ... )
    >>> filled = pn.pyra.impute(gappy, entity="sensor", time="hour")
    >>> filled["inside"].null_count()
    0
    >>> bool(abs(filled["inside"][250] - df["inside"][250]) < 0.05)
    True
    """
    model = PyraImpute(preset, season=season)
    n_warm = check_warmup(warmup, preset)
    frame, ent, tim, names = read_panel(data, columns, entity, time)
    wrong = [c for c in names if not frame[c].dtype.is_numeric()]
    if wrong:
        raise ValueError(f"Columns must be numeric: {wrong}")
    x = values(frame, names)
    infinite = [names[j] for j in np.flatnonzero(np.isinf(x).any(axis=0))]
    if infinite:
        raise ValueError(
            f"Infinite values in {infinite}. Mark missing readings with null."
        )

    gap = np.isnan(x)
    out = x.copy()
    sizes = frame.group_by(ent, maintain_order=True).len()["len"].to_list()
    short, unlearned = 0, 0
    hi = 0
    for size in sizes:
        lo, hi = hi, hi + size
        mid = lo + n_warm
        if hi <= mid:
            short += bool(gap[lo:hi].any())
        elif gap[mid:hi].any():
            model._fit(x[lo:mid])
            out[mid:hi] = model.readout(x[mid:hi])
            unlearned += int(np.isnan(out[mid:hi]).any(axis=0).sum())
    if short and max(sizes) <= n_warm:
        raise ValueError(
            f"The first {n_warm} rows of each entity are the warm-up, and the longest "
            f"entity has {max(sizes)}, so no gap can be filled. Pass a smaller "
            "warmup, or fill short series with pn.impute(method='ffill')."
        )
    if short or unlearned:
        warnings.warn(
            f"Some gaps stay empty: {short} entities with gaps have no more than the "
            f"{n_warm} warm-up rows, and {unlearned} columns (counted per entity) have "
            f"fewer than {READINGS} readings, or only one value, in the warm-up.",
            UserWarning,
            stacklevel=3,  # one for `billed`
        )

    filled = pl.DataFrame({c: out[:, i] for i, c in enumerate(names)})
    known = pl.DataFrame(
        {c: gap[:, i] & ~np.isnan(out[:, i]) for i, c in enumerate(names)}
    )
    new = []
    for c in names:
        kind = pl.Float32 if frame[c].dtype == pl.Float32 else pl.Float64
        old = frame[c].cast(kind)
        new.append(filled[c].cast(kind).zip_with(known[c], old).alias(c))
    return like(data, frame.with_columns(new), ent, tim)
