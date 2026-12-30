"""Optional causal estimators for gaps and anomalies on individual streams."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import polars as pl

from ._inputs import Prepared, prepare
from ._internal._meter import billed, note_size
from ._temporal import _visible


def _positive(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _channels(p: Prepared) -> Iterator[tuple[str, slice, np.ndarray]]:
    """Yield contiguous float64 observations without mixing channels or entities."""
    note_size(p.frame.height, len(p.columns))
    start = 0
    for group in p.frame.partition_by(p.entity, maintain_order=True):
        rows = slice(start, start + group.height)
        for name in p.columns:
            yield (
                name,
                rows,
                np.ascontiguousarray(group[name].cast(pl.Float64).to_numpy()),
            )
        start += group.height


def _fill(x: np.ndarray, window: int, season: int | None, method: str) -> np.ndarray:
    # x is immutable evidence. Estimates are written only to out.
    if np.isinf(x).any():
        raise ValueError("Infinite reading. Mark missing values with null or NaN.")
    out = x.copy()
    for i in np.flatnonzero(np.isnan(x)):
        before = x[max(0, i - window) : i][::-1]
        valid = np.flatnonzero(np.isfinite(before))
        if not valid.size:
            continue
        if method == "last":
            out[i] = before[valid[0]]
            continue
        age = valid + 1
        weight = 1.0 / np.square(age.astype(np.float64))
        scale = max(float(np.abs(before[valid]).max()), 1.0)
        normalized = before[valid] / scale
        nearby = np.average(normalized, weights=weight)
        if season is not None:
            phase = age % season == 0
            if phase.any():
                # Let past cycles carry more weight as the last observation ages.
                anchor = np.average(normalized[phase], weights=weight[phase])
                nearby = anchor + (nearby - anchor) / (1.0 + age[0])
        out[i] = min(1.0, max(-1.0, float(nearby))) * scale
    return out


@billed("fill_history")
def fill_history(
    data: Any,
    *,
    columns: str | Sequence[str] | None = None,
    window: int = 96,
    method: str = "weighted",
    season: int | None = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
) -> pl.DataFrame:
    """Fill gaps from genuine readings in a bounded trailing window.

    Parameters
    ----------
    data : array-like, series or table
        Mark gaps with null or NaN. Keep a row for each missing step.
    columns : str or sequence of str, optional
        Numeric channels to fill independently.
    window : int
        Number of previous visible rows. Weights decay with squared age.
    method : str
        "weighted" uses inverse squared ages. "last" carries the last
        genuine reading within the window. It cannot use a season.
    season : int, optional
        Cycle length in rows, at most window. Blend matching phases with
        nearby readings, leaning more on past cycles during longer outages.
    entity, time, time_axis, kind : optional
        Override inferred keys or layout. Row counts measure elapsed steps
        only for regularly sampled data.
    as_of, available_at : optional
        Inclusive cutoff and publication clock. Late reports are excluded.

    Returns
    -------
    polars.DataFrame
        Rows sorted by entity and time. Selected columns become Float64.
        Gaps without an observed neighbour in the window remain null.

    Raises
    ------
    ValueError
        For infinite readings or invalid window or season lengths.

    Leak-safety
    -----------
    Only earlier observations of the same entity and channel contribute.
    A fill is never reused. For each event keep the latest version available
    at that event. Omit events with no timely version.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.fill_history([4.0, None, None], window=1)["value"].to_list()
    [4.0, 4.0, None]
    """
    window = _positive("window", window)
    if method not in ("last", "weighted") or (method == "last" and season is not None):
        raise ValueError(
            "Use weighted with an optional season or last without a season"
        )
    if season is not None:
        season = _positive("season", season)
        if season > window:
            raise ValueError("season must not exceed window")
    p = prepare(
        data,
        task="stream",
        columns=columns,
        entity=entity,
        time=time,
        available_at=available_at,
        as_of=as_of,
        time_axis=time_axis,
        kind=kind,
    )
    filled = {k: np.empty(p.frame.height, dtype=np.float64) for k in p.columns}
    for name, rows, x in _channels(p):
        filled[name][rows] = _fill(x, window, season, method)
    out = p.frame.with_columns(
        pl.Series(k, v, nan_to_null=True) for k, v in filled.items()
    )
    return _visible(out, p)


def _trajectory(
    x: np.ndarray, history: int, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split the ridge reconstruction objective into state and residual energy."""
    train = x[:history]
    centre = train.mean()
    scale = train.std()
    if scale == 0:
        # A flat reference has no statistical unit. Express deviations in input units.
        scale = 1.0
    windows = np.lib.stride_tricks.sliding_window_view((x - centre) / scale, window)
    # Freeze the covariance of normal trajectories before the first live score.
    n = history - window + 1
    reference = np.ascontiguousarray(windows[:n])
    spectrum, axes = np.linalg.eigh((reference.T @ reference) / n)
    spectrum = np.maximum(spectrum, 0.0)
    ridge = 0.05
    # In each principal direction with variance v, a projection a contributes
    # v*a²/(v+ridge)² to latent-state cost and ridge*a²/(v+ridge)² to residual.
    state = np.empty(len(x) - history)
    residual = np.empty_like(state)
    for start in range(0, len(state), 1024):
        segment = windows[n + start : n + start + 1024]
        # Fix the reduction order per row, even when the final batch grows.
        projection = np.einsum("ij,jk->ik", segment, axes, order="C", optimize=False)
        energy = np.square(projection / (spectrum + ridge))
        end = start + len(segment)
        state[start:end] = (energy * spectrum).mean(axis=1)
        residual[start:end] = ridge * energy.mean(axis=1)
    if not np.isfinite(state + residual).all():
        raise ValueError("Trajectory score overflowed. Rescale the input readings.")
    return state, residual


@billed("score_trajectory")
def score_trajectory(
    data: Any,
    *,
    columns: str | Sequence[str] | None = None,
    history: int = 200,
    window: int = 8,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
    time_axis: int | None = None,
    kind: str | None = None,
) -> pl.DataFrame:
    """Score unusual trailing windows against a fixed training history.

    Parameters
    ----------
    data : array-like, series or table
        Complete, ordered readings. Supply regular steps for seasonal patterns.
    columns : str or sequence of str, optional
        Learn each numeric channel independently within each entity.
    history : int
        Initial normal rows per entity. Must cover at least two windows.
    window : int
        Length of a trajectory in rows, from 2 to 64 inclusive.
    entity, time, time_axis, kind : optional
        Override inferred keys or layout.
    as_of, available_at : optional
        Inclusive cutoff and publication clock. Late reports are excluded.

    Returns
    -------
    polars.DataFrame
        Sorted input with three extra columns. A ridge projection onto the
        training trajectories assigns a cost to unusual coefficients
        (state_score) and to unexplained departures (residual_score).
        Their sum is anomaly_score. Keep the channel with the largest sum.
        Scores are relative to each entity's history, with no probability
        interpretation. All three are null through the training rows.

    Raises
    ------
    ValueError
        For incomplete readings, invalid settings or existing score columns.

    Leak-safety
    -----------
    The training history fixes the centre, scale and trajectory covariance.
    Each subsequent score uses a window ending at the current observation.
    Only versions released by their event time are included.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.score_trajectory([1.0]*32 + [5.0], history=32)["anomaly_score"][-1] > 0
    True
    """
    history = _positive("history", history)
    window = _positive("window", window)
    if not 2 <= window <= 64:
        raise ValueError("window must be between 2 and 64")
    if history < 2 * window:
        raise ValueError("history must cover at least two windows")
    p = prepare(
        data,
        task="stream",
        columns=columns,
        entity=entity,
        time=time,
        available_at=available_at,
        as_of=as_of,
        time_axis=time_axis,
        kind=kind,
    )
    scores = ("state_score", "residual_score", "anomaly_score")
    if any(k in p.frame for k in scores):
        raise ValueError(
            "Rename existing state_score, residual_score or anomaly_score columns"
        )
    out = np.full((3, p.frame.height), np.nan)
    for name, rows, x in _channels(p):
        if not np.isfinite(x).all():
            raise ValueError(
                f"Trajectory scoring needs complete finite readings in {name!r}"
            )
        if len(x) <= history:
            continue
        state, residual = _trajectory(x, history, window)
        total = state + residual
        live = out[:, rows.start + history : rows.stop]
        better = np.isnan(live[2]) | (total > live[2])
        live[:, better] = np.stack([state[better], residual[better], total[better]])
    frame = p.frame.with_columns(
        pl.Series(k, v, nan_to_null=True) for k, v in zip(scores, out, strict=True)
    )
    return _visible(frame, p)
