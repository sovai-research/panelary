"""``pn.pyra.forecast``: forecast every entity of a panel."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from panelary._internal._meter import billed
from panelary.pyra._forecast._model import MIN_ROWS, PyraForecast
from panelary.pyra._frame import read_panel

if TYPE_CHECKING:
    from panelary.pyra._frame import Panel

_NEW = ("horizon", "mean", "lower", "upper")


@billed("PyraForecast")
def forecast(
    data: Panel,
    *,
    horizon: int,
    column: str,
    season: int = 1,
    entity: str | None = None,
    time: str | None = None,
) -> pl.DataFrame:
    """Forecast one column for every entity, with a mean and an 80% range.

    Entities may have different lengths and end at different times. Each one is
    forecast from its own last row on.

    Parameters
    ----------
    data : PanelFrame, polars.DataFrame or polars.LazyFrame
        A long table with one row per entity and time.
    horizon : int
        How many steps to forecast.
    column : str
        The numeric column to forecast. It must have no missing values.
    season : int, default 1
        Steps in one season: 12 for monthly data with a yearly season, 7 for daily
        data with a weekly one. 1 means none.
    entity, time : str, optional
        The key columns. Default to the first two columns, or to the keys of the
        PanelFrame.

    Returns
    -------
    polars.DataFrame
        One row per entity and step, with the entity, ``horizon`` (1, 2, ...), the
        future time under the name of the time column, ``mean``, ``lower`` and
        ``upper``. The last two are the 10th and 90th percentiles.

        The future time continues the step of the data: a fixed step in whole
        numbers, dates or datetimes, calendar months (also month ends) or weekdays.
        If no such step fits every row, the column is null and a warning says so.

    Raises
    ------
    ValueError
        For missing or infinite values, an entity with fewer than four rows, a
        repeated (entity, time) pair, or a column that is not numeric.

    Notes
    -----
    Rows are read as evenly spaced. A gap is not noticed, so fill it first, for
    example with :func:`~panelary.pyra.impute`.

    **Entities learn from each other, by design**: another entity's past can move
    a forecast a little. For an entity on its own the range is far too narrow,
    and a warning says so.
    See :class:`~panelary.pyra.PyraForecast` for what is shared, for the settings
    and for how often the range holds.

    Leak-safety
    -----------
    A forecast uses only the rows you pass, and none dated after the entity's own
    last row: changing the later values of other entities does not move it. How
    many later rows they have still can, a little, because practice windows are
    counted back from each entity's last row. For a backtest, cut the panel at each
    test date and call the function on what is left.

    Examples
    --------
    >>> from datetime import date
    >>> import polars as pl
    >>> import panelary as pn
    >>> months = pl.date_range(date(2023, 1, 1), date(2024, 12, 1), "1mo", eager=True)
    >>> sales = pl.DataFrame({
    ...     "shop": ["A"] * 24 + ["B"] * 24,
    ...     "month": pl.concat([months, months]),
    ...     "sales": [100.0 + i for i in range(24)] + [50.0] * 24,
    ... })
    >>> out = pn.pyra.forecast(sales, horizon=2, column="sales")
    >>> out.select("shop", "horizon", "month", pl.col("mean").round(0))
    shape: (4, 4)
    ┌──────┬─────────┬────────────┬───────┐
    │ shop ┆ horizon ┆ month      ┆ mean  │
    │ ---  ┆ ---     ┆ ---        ┆ ---   │
    │ str  ┆ i64     ┆ date       ┆ f64   │
    ╞══════╪═════════╪════════════╪═══════╡
    │ A    ┆ 1       ┆ 2025-01-01 ┆ 124.0 │
    │ A    ┆ 2       ┆ 2025-02-01 ┆ 125.0 │
    │ B    ┆ 1       ┆ 2025-01-01 ┆ 50.0  │
    │ B    ┆ 2       ┆ 2025-02-01 ┆ 50.0  │
    └──────┴─────────┴────────────┴───────┘
    """
    if not isinstance(column, str):
        raise ValueError(f"column must be the name of one column, got {column!r}")
    frame, ent, tim, _ = read_panel(data, column, entity, time)
    taken = sorted({ent, tim} & set(_NEW))
    if taken:
        raise ValueError(f"Rename the key columns {taken}: the result uses those names")
    if not frame[column].dtype.is_numeric():
        raise ValueError(f"{column!r} must be numeric, got {frame[column].dtype}")
    value = pl.col(column).cast(pl.Float64)
    broken = frame.filter(~value.is_finite().fill_null(False))[ent].unique().sort()
    if len(broken):
        raise ValueError(
            f"{column!r} has missing or infinite values for {_some(broken)}. Fill them "
            "first, for example with pn.pyra.impute, or drop those rows."
        )
    by_entity = frame.group_by(ent, maintain_order=True).agg(
        pl.len().alias("rows"), pl.col(tim).last().alias("last")
    )
    short = by_entity.filter(pl.col("rows") < MIN_ROWS)[ent]
    if len(short):
        raise ValueError(
            f"Every entity needs at least {MIN_ROWS} rows. Too few for {_some(short)}."
        )
    stop = by_entity["rows"].to_numpy().cumsum()
    series = np.split(frame.select(value).to_series().to_numpy(), stop[:-1])
    # Where on the panel's own calendar each entity ends.
    calendar = frame[tim].rank("dense").to_numpy()
    model = PyraForecast().fit(
        series, horizon, season, ends=calendar[stop - 1].astype(np.int64)
    )
    model._names = by_entity[ent].to_list()
    out = model.forecast()
    if len(series) == 1:
        warnings.warn(
            "pn.pyra.forecast: with a single entity, `lower` and `upper` are far too "
            "close together for an 80% range. `mean` is still usable. Pass related "
            "entities together to get a better range.",
            UserWarning,
            stacklevel=3,  # one for `billed`
        )
    h = out["mean"].shape[1]
    return pl.DataFrame(
        [
            by_entity[ent].gather(np.repeat(np.arange(len(series)), h)),
            pl.Series("horizon", np.tile(np.arange(1, h + 1), len(series)), pl.Int64),
            _future(frame, ent, tim, by_entity["last"], h),
            *(pl.Series(name, out[name].ravel()) for name in _NEW[1:]),
        ]
    )


def _some(names: pl.Series) -> str:
    shown = ", ".join(repr(v) for v in names.head(3).to_list())
    return shown if len(names) <= 3 else f"{shown} and {len(names) - 3} more"


# A step rule takes a time expression ``k`` steps ahead.
_Rule = Callable[[pl.Expr, int], pl.Expr]


def _rules(now: pl.Series, after: pl.Series) -> list[_Rule]:
    """The step rules worth trying, from the first pair of rows."""
    kind = now.dtype
    if kind.is_integer():
        step = int(after[0]) - int(now[0])
        return [lambda t, k: (t.cast(pl.Int64) + k * step).cast(kind)]
    if not isinstance(kind, (pl.Date, pl.Datetime)):
        return []
    rules: list[_Rule] = []
    a, b = now[0], after[0]
    months = 12 * (b.year - a.year) + b.month - a.month
    if months > 0:
        rules.append(lambda t, k: t.dt.offset_by(f"{k * months}mo"))
        rules.append(lambda t, k: t.dt.offset_by(f"{k * months}mo").dt.month_end())
    size = int(after.to_physical()[0]) - int(now.to_physical()[0])
    unit = kind.time_unit if isinstance(kind, pl.Datetime) else "d"
    rules.append(lambda t, k: t.dt.offset_by(f"{k * size}{unit}"))
    days = (b.replace(tzinfo=None) - a.replace(tzinfo=None)).days if unit != "d" else 0
    if days > 0:  # whole days on a clock that changes for summer time
        rules.append(lambda t, k: t.dt.offset_by(f"{k * days}d"))
    if (now.dt.weekday() <= 5).all() and (after.dt.weekday() <= 5).all():
        rules.append(lambda t, k: t.dt.add_business_days(k))
    return rules


def _future(
    frame: pl.DataFrame, ent: str, tim: str, last: pl.Series, h: int
) -> pl.Series:
    """The next ``h`` times of every entity, or nulls when no one step fits."""
    pairs = frame.select(
        now=pl.col(tim), after=pl.col(tim).shift(-1).over(ent)
    ).drop_nulls()
    for rule in _rules(pairs["now"], pairs["after"]):
        if pairs.select((rule(pl.col("now"), 1) == pl.col("after")).all()).item():
            ahead = last.to_frame("last").select(
                rule(pl.col("last"), k).alias(str(k)) for k in range(1, h + 1)
            )
            flat = ahead.select(pl.concat_list(pl.all())).to_series().explode()
            return flat.alias(tim)
    warnings.warn(
        f"{tim!r} has no regular step of whole numbers, dates or datetimes, so the "
        "future times are null. The rows were forecast as if evenly spaced: fill any "
        "gaps first.",
        UserWarning,
        stacklevel=4,  # one for `billed`
    )
    return pl.Series(tim, [None], dtype=frame[tim].dtype).new_from_index(
        0, len(last) * h
    )
