"""Descriptive statistics for a single visible training snapshot."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import polars as pl

from ._inputs import _TEMPORAL, _describe, _free, _inspection
from ._internal._meter import billed, note_size

# Fixed work per feature, independent of how much future data exists.
_MAX_ENTITIES = 64
_WINDOW = 512
_MAX_PERIOD = 128


def _moments(x: np.ndarray) -> tuple[float | None, float | None]:
    """Population moments for finite values, including near-float-limit inputs."""
    if not x.size:
        return None, None
    magnitude = float(np.max(np.abs(x)))
    if not magnitude:
        return 0.0, 0.0
    scaled = x / magnitude
    return float(scaled.mean()) * magnitude, min(float(scaled.std()), 1.0) * magnitude


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or a.min() == a.max() or b.min() == b.max():
        return None
    a = a - a.mean()
    b = b - b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not norm:
        return None
    return float(np.clip((a @ b) / norm, -1.0, 1.0))


def _period(x: np.ndarray) -> tuple[int | None, float | None]:
    """Find a repeated shape after removing drift on a complete, regular tail."""
    n = len(x)
    if n < 12 or not np.isfinite(x).all():
        return None, None
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    x = x - x.mean()
    y = x - t * ((t @ x) / (t @ t))
    energy = float(y @ y)
    if energy <= 1e-10 * float(x @ x):
        return None, None

    # A perfect repetition has constant paired differences, even with linear
    # drift. Compute the variance of y[p:] - y[:-p] at every lag at once.
    # Include one neighbour on each side so a smooth decay cannot win at 2.
    lags = np.arange(1, min(_MAX_PERIOD, n // 3) + 2)
    pairs = n - lags
    sums = np.r_[0.0, np.cumsum(y)]
    squares = np.r_[0.0, np.cumsum(y * y)]
    cross = np.correlate(y, y, "full")[n - 1 + lags]
    delta = sums[n] - sums[lags] - sums[pairs]
    error = squares[n] - squares[lags] + squares[pairs] - 2 * cross
    score = 1 - (error - delta**2 / pairs) / (2 * pairs * energy / n)
    centre = score[1:-1]
    peaks = np.flatnonzero(
        (centre >= 0.80)
        & (centre > score[:-2])
        & (centre >= score[2:])
        & (np.minimum.accumulate(score[:-2]) <= 0.30)
    )
    if not peaks.size:
        return None, None
    # Among comparable repetitions prefer the fundamental over a multiple.
    best = int(peaks[centre[peaks] >= centre[peaks].max() - 0.02][0])
    return best + 2, min(float(centre[best]), 1.0)


def channel_profile(values: np.ndarray) -> dict[str, Any]:
    """Describe one already eligible, ordered, equally spaced numeric prefix.

    Non-finite values mark gaps. No resampling, interpolation or gap compression
    takes place. Serial statistics use at most the last 512 positions.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not x.size:
        raise ValueError("Expected one nonempty channel")
    valid = np.isfinite(x)
    observed = x[valid]
    mean, scale = _moments(observed)
    tail = x[-_WINDOW:]
    mask = valid[-_WINDOW:]
    if mask.any():
        magnitude = float(np.abs(tail[mask]).max())
        if magnitude:
            tail = tail / magnitude
    adjacent = mask[:-1] & mask[1:]
    period, strength = _period(tail)
    return {
        "mean": mean,
        "scale": scale,
        "missing_fraction": (x.size - observed.size) / x.size,
        "zero_fraction": float(np.mean(observed == 0)) if observed.size else None,
        "trailing_missing": int(np.argmax(valid[::-1])) if observed.size else len(x),
        "trend": _correlation(np.flatnonzero(mask).astype(np.float64), tail[mask]),
        "lag1": _correlation(tail[:-1][adjacent], tail[1:][adjacent]),
        "period": period,
        "strength": strength,
    }


def _regular(clock: np.ndarray) -> bool | None:
    if len(clock) < 3:
        return None
    # Preserve integer ticks, including nanosecond differences after 1970.
    with np.errstate(over="ignore"):
        gaps = np.diff(clock)
        if gaps.dtype.kind == "f":
            return bool(
                np.isfinite(gaps).all()
                and np.allclose(gaps, gaps[0], rtol=1e-9, atol=0)
            )
        return bool(np.all(gaps == gaps[0]))


def _median(items: list[dict[str, Any]], key: str) -> float | None:
    values = sorted(item[key] for item in items if item[key] is not None)
    if not values:
        return None
    mid = len(values) // 2
    if len(values) % 2:
        return float(values[mid])
    return float(values[mid - 1] / 2 + values[mid] / 2)


def _histories(
    result: dict[str, Any], frame: pl.DataFrame
) -> list[tuple[slice, bool | None]]:
    """Locate contiguous entity histories after sorting the eligible rows."""
    entity, time = result["entity"], result["time"]
    groups = frame.group_by(entity, maintain_order=True).len(name=_free(frame, "count"))
    lengths = groups.to_series(1).to_numpy().astype(np.int64)
    ends = lengths.cumsum()
    # Deterministic, bounded sample without exposing the entity keys. Sorting
    # by a seeded hash avoids always studying the first alphabetic entities.
    take = np.arange(len(lengths))
    if len(take) > _MAX_ENTITIES:
        take = groups[entity].hash(seed=0).arg_sort().head(_MAX_ENTITIES).to_numpy()
    clocks = frame[time].to_physical().to_numpy()
    parts = [slice(ends[i] - lengths[i], ends[i]) for i in take]
    histories = [(part, _regular(clocks[part])) for part in parts]
    known = [r for _, r in histories if r is not None]
    result.update(
        median_length=float(np.median(lengths)),
        entities_profiled=len(histories),
        regular=all(known) if known else None,
        regular_fraction=sum(known) / len(known) if known else None,
    )
    return histories


def _serial(
    values: np.ndarray, histories: list[tuple[slice, bool | None]]
) -> dict[str, Any]:
    """Reduce only within-entity diagnostics, giving each history equal weight."""
    channels = [channel_profile(values[part]) for part, _ in histories]
    regular = [
        channel for channel, (_, ok) in zip(channels, histories, strict=True) if ok
    ]
    means = [c["mean"] for c in channels if c["mean"] is not None]
    votes = Counter(c["period"] for c in regular if c["period"] is not None)
    winner, count = votes.most_common(1)[0] if votes else (None, 0)
    share = count / len(channels)
    supporting = [c for c in regular if c["period"] == winner]
    return {
        "within_scale": _median(channels, "scale"),
        "between_scale": _moments(np.asarray(means, dtype=np.float64))[1],
        "trailing_missing": _median(channels, "trailing_missing"),
        "max_trailing_missing": max(c["trailing_missing"] for c in channels),
        "trend": _median(regular, "trend"),
        "lag1": _median(regular, "lag1"),
        "period": winner if share > 0.5 else None,
        "strength": _median(supporting, "strength") if share > 0.5 else None,
        "period_fraction": share,
    }


@billed("profile")
def profile(
    data: Any, *, task: str = "auto", target: str | None = None, **keys: Any
) -> dict[str, Any]:
    """Profile the observations available at one decision.

    Parameters
    ----------
    data
        Series, matrix, tensor, table or panel. Pass only the training fold
        or set an observation cutoff. Repeat this call at each new decision.
    task
        Same layout rules as ``ng.inspect``. A matrix has independent rows
        unless a temporal task, temporal layout or time axis orders it.
    target
        Outcome to exclude. Required for predict and select. With auto this
        chooses predict's training-row and label release rules.
    **keys
        Input options accepted by ``ng.inspect``, including ``as_of``,
        ``available_at``, ``known_at``, ``time``, ``entity`` and ``columns``.

    Returns
    -------
    dict
        JSON-safe feature summaries. Serial features use separate histories
        for up to 64 entities and the latest 512 positions of each. Periods
        are descriptive estimates in observed steps, subject to agreement
        by a strict majority. See the profiling guide for field definitions.

    Raises
    ------
    ValueError
        If the input, cutoff or target cannot define a training snapshot.

    Examples
    --------
    >>> from nogpu import ng
    >>> ng.profile([0, 1, None, 9], as_of=2)["profile"]["value"]["trailing_missing"]
    1.0
    """
    if task == "auto" and target is not None:
        task = "predict"
    if task in ("predict", "select") and target is None:
        raise ValueError("Pass target= to profile supervised training rows")
    p, frame, names = _inspection(data, task, target, keys)
    note_size(frame.height, len(names))
    ordered = (
        p.kind in ("series", "panel", "tensor")
        or task in _TEMPORAL
        or keys.get("time_axis") is not None
    )
    if ordered and task not in _TEMPORAL and task != "auto":
        frame = frame.sort(p.entity, p.time)
    result = _describe(p, frame, names)
    numeric = {name for name in names if frame[name].dtype.is_numeric()}
    result.update(
        ordered=ordered,
        dimensions=len(names),
        numeric_dimensions=len(numeric),
        median_length=1.0,
        entities_profiled=0,
        regular=None,
        regular_fraction=None,
    )
    histories = _histories(result, frame) if ordered else []
    for name in names:
        stats = result["profile"][name]
        stats["missing_fraction"] = stats["missing"] / frame.height
        if name in numeric:
            x = frame[name].cast(pl.Float64).to_numpy()
            finite = x[np.isfinite(x)]
            stats["zero_fraction"] = (
                float(np.mean(finite == 0)) if finite.size else None
            )
            stats["scale"] = _moments(finite)[1]
            if histories:
                stats.update(_serial(x, histories))
    return result
