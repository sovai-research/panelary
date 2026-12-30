"""One group per entity of a panel."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from panelary._internal._meter import billed
from panelary.pyra._cluster import _history
from panelary.pyra._cluster._model import PyraCluster
from panelary.pyra._frame import read_panel, values

if TYPE_CHECKING:
    from panelary.pyra._frame import Panel

__all__ = ["cluster"]


def _until(frame: pl.DataFrame, time: str, at: Any) -> pl.DataFrame:
    if at is None:
        return frame
    if isinstance(at, str) and frame.schema[time].is_temporal():
        kind = date if frame.schema[time] == pl.Date else datetime
        at = kind.fromisoformat(at)
    frame = frame.filter(pl.col(time) <= pl.lit(at))
    if not frame.height:
        raise ValueError(f"No rows at or before {at}")
    return frame


def _histories(
    frame: pl.DataFrame, entity: str, time: str, names: list[str], changes: str | None
) -> np.ndarray:
    """Entity by date by column on the dates of all entities together."""
    i = frame[entity].rle_id().to_numpy().astype(np.int64)
    j = frame[time].rank("dense").to_numpy().astype(np.int64) - 1
    x = np.full((i[-1] + 1, j.max() + 1, len(names)), np.nan)
    x[i, j] = values(frame, names)
    if changes is None:
        return x
    # On the shared dates: a missing value leaves both changes around it missing.
    if changes == "returns":
        x[x <= 0] = np.nan
        return x[:, 1:] / x[:, :-1] - 1.0
    return np.diff(x, axis=1)


@billed("PyraCluster")
def cluster(
    data: Panel,
    *,
    n_clusters: int | None = None,
    columns: str | Sequence[str] | None = None,
    at: Any = None,
    by: str = "history",
    changes: str | None = None,
    half_life: float | None = None,
    max_clusters: int = 32,
    random_state: int = 0,
    entity: str | None = None,
    time: str | None = None,
) -> pl.DataFrame:
    """Put each entity of a panel into one group, as of one date.

    An entity becomes one point in one of two ways:

    * ``by="history"`` groups entities that *move together*. Each column of each
      entity is centred on its own mean, clipped at 1.5 standard deviations and
      weighted so that recent dates count more. Two entities are close when they
      relate in the same way to all the others. Levels do not matter, so pass
      changes, or let ``changes`` make them.
    * ``by="latest"`` groups entities that *look alike now*. It takes the last row
      of each entity and hands those rows to :class:`PyraCluster` as a table, with
      the setting measured at https://nogpu.ai/d/clu.

    Parameters
    ----------
    data : PanelFrame | polars.DataFrame | polars.LazyFrame
        Long panel, at most one row per entity and time.
    n_clusters : int, optional
        The number of groups. ``None`` estimates it, up to ``max_clusters``. For
        histories that is about the square root of half the number of entities,
        unless the data shows a clear number of groups.
    columns : str or sequence of str, optional
        What to compare. Defaults to every numeric column but the keys.
    at : date, datetime, str or number, optional
        Use only rows at or before this time. Defaults to all rows.
    by : {"history", "latest"}, default "history"
        What an entity is compared on, as above.
    changes : {"returns", "difference"}, optional
        For ``by="history"``: replace each column by its change from one date to
        the next, relative or absolute. Use ``"returns"`` for prices. The dates are
        those of the whole panel, so a gap is never bridged.
    half_life : float, optional
        For ``by="history"``: a date this many dates back counts half as much as
        the last one. Defaults to a quarter of the dates. ``math.inf`` makes all
        dates count the same.
    max_clusters : int, default 32
        The most groups an estimate may return.
    random_state : int, default 0
        Seed.
    entity, time : str, optional
        Panel keys, needed only when ``data`` is a bare Polars frame.

    Returns
    -------
    polars.DataFrame
        One row per entity seen by ``at``, sorted: the entity and ``cluster``
        (``Int32``). ``cluster`` is null for an entity that cannot be compared:
        fewer than three values or no change in any column (``"history"``), or a
        missing value in its last row (``"latest"``). The numbers are names without
        an order, and do not carry over from one call to the next.

    Raises
    ------
    ValueError
        If no entity can be compared, there are fewer entities than groups, no row
        is at or before ``at``, or the keys are missing or repeated.
    ImportError
        If SciPy is missing (``pip install 'panelary[pyra]'``).

    Leak-safety
    -----------
    Rows after ``at`` are dropped before anything is computed, so the groups at
    ``at`` never change when later data arrives. They do use every date up to
    ``at``: joining them onto earlier rows of the panel is lookahead. For groups
    through time call once per date and use each result from that date on.

    See Also
    --------
    PyraCluster : the model itself, with ``predict`` for new rows.
    panelary.cluster : groups by the shape of a series, with a distance per row.

    Examples
    --------
    Six stocks that follow two different markets:

    >>> import numpy as np
    >>> import polars as pl
    >>> import panelary as pn
    >>> rng = np.random.default_rng(0)
    >>> market = rng.normal(size=(2, 60))
    >>> df = pl.concat(
    ...     pl.DataFrame({"ticker": name, "day": range(60), "ret": market[i % 2]})
    ...     .with_columns(pl.col("ret") + rng.normal(scale=0.3, size=60))
    ...     for i, name in enumerate("ABCDEF")
    ... )
    >>> out = pn.pyra.cluster(df, n_clusters=2, entity="ticker", time="day")
    >>> out.group_by("cluster").agg("ticker").sort(pl.col("ticker").list.first())[
    ...     "ticker"
    ... ].to_list()
    [['A', 'C', 'E'], ['B', 'D', 'F']]
    """
    if by not in ("history", "latest"):
        raise ValueError(f"by must be 'history' or 'latest', got {by!r}")
    if changes not in (None, "returns", "difference"):
        raise ValueError(f"changes must be 'returns' or 'difference', got {changes!r}")
    if by == "latest" and (changes is not None or half_life is not None):
        raise ValueError("changes and half_life apply to by='history'")
    model = PyraCluster(
        n_clusters,
        rows="history" if by == "history" else "features",
        half_life=half_life,
        max_clusters=max_clusters,
        random_state=random_state,
    )
    frame, ent, tim, names = read_panel(data, columns, entity, time)
    frame = _until(frame, tim, at)
    with np.errstate(over="ignore", invalid="ignore"):
        if by == "history":
            x = _histories(frame, ent, tim, names, changes).astype(np.float32)
            x = _history.cube(x)
            decay = _history.recency(x.shape[1], half_life)
            ok = _history.standardise(x, decay)[1]
        else:
            frame = frame.group_by(ent, maintain_order=True).last()
            x = values(frame, names)
            ok = np.isfinite(x).all(axis=1)
    if not ok.any():
        raise ValueError(
            "No entity can be compared: "
            + (
                "each needs three values that are not all the same"
                if by == "history"
                else "every last row has a missing value"
            )
        )
    if n_clusters is not None and n_clusters > ok.sum():
        raise ValueError(
            f"n_clusters={n_clusters}, but only {ok.sum()} entities can be compared"
        )
    label = np.full(len(ok), -1, np.int32)
    label[ok] = model.fit(x[ok]).labels_
    out = frame.select(pl.col(ent).unique(maintain_order=True))
    found = pl.Series("cluster", label)
    return out.with_columns(pl.when(found >= 0).then(found).alias("cluster"))
