"""Single-history forecast ranges from completed out-of-sample errors."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import polars as pl

from ._inputs import Prepared, prepare
from ._temporal import _forecast_origins, _visible


def _steps(value: int, name: str, minimum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be a whole number of at least {minimum}")
    return int(value)


def _history(data: Any, snapshot: Prepared, stop: int) -> np.ndarray:
    """Recover the exact version of every reading known at a historical origin."""
    frame = snapshot.frame.head(stop)
    name = snapshot.columns[0]
    if snapshot.available_at is not None:
        # A later revision can hide an earlier version of the same reading.
        # Resolve from raw records at each cutoff, keeping nanosecond precision.
        clock = frame[snapshot.time]
        frame = prepare(
            data,
            task="forecast",
            entity=None if snapshot.synthetic_entity else snapshot.entity,
            time=snapshot.time,
            columns=name,
            available_at=snapshot.available_at,
            as_of=clock.tail(1),
        ).frame
        if not frame[snapshot.time].equals(clock):
            raise ValueError(
                "A reading was unavailable at a calibration origin. "
                "Each replay needs a complete, evenly spaced history."
            )
    values = frame[name].cast(pl.Float64).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Each calibration origin needs finite readings.")
    return values


def calibrate_forecast(
    data: Any,
    *,
    horizon: int = 1,
    season: int = 1,
    windows: int = 16,
    delay: int = 0,
    point: str = "forecast_a",
    column: str | None = None,
    entity: str | None = None,
    time: str | None = None,
    as_of: Any = None,
    available_at: str | None = None,
) -> pl.DataFrame:
    """Estimate ranges from completed errors, keeping the A forecast by default.

    Parameters
    ----------
    data : array-like, series or table
        One finite, regularly spaced history. Supply at least
        ``max(4, 2 * season) + windows * horizon + delay`` visible readings.
    horizon, season : int
        Steps ahead and steps per cycle, as in ``ng.forecast_a``.
    windows : int
        Number of non-overlapping past forecasts. At least four. Each costs
        one additional fit of the same model on its own training prefix.
    delay : int
        Extra steps to wait after a complete forecast before using its errors.
        This delays feedback only. The final point forecast uses current inputs.
    point : str
        Use "forecast_a" for the native point or "last" for persistence.
        "recent" chooses the lowest mean absolute error and "weighted"
        blends by inverse error, using the last eight eligible forecast
        blocks for every decision. Candidates are the native point, last
        value, seasonal repeat and a level-adjusted seasonal repeat.
        These experimental rules need another eight horizons plus delay
        and at least season + horizon observations at the earliest fit.
    column, entity, time : str, optional
        Target and key columns. Limit the input to one entity.
    as_of, available_at : optional
        Inclusive decision cutoff and publication clock. Supply ``as_of`` when
        the history contains publication times.

    Returns
    -------
    polars.DataFrame
        As for ``ng.forecast_a``, with a symmetric empirical 80% range around
        each mean. Coverage can vary under drift or serial dependence.

    Raises
    ------
    ValueError
        For a short, incomplete or irregular history, invalid settings, or
        multiple entities or targets.

    Leak-safety
    -----------
    Each past model sees only readings published by its own origin. Actuals
    use the latest versions visible at the feedback cutoff. With no extra
    delay this is the supplied decision cutoff. With a delay, it is the
    event time that many steps before the last visible reading. Reapply
    ``as_of`` at every decision in a backtest.

    Examples
    --------
    >>> from nogpu import ng
    >>> history = [float(i % 7) + i / 10 for i in range(84)]
    >>> ng.calibrate_forecast(history, horizon=4, season=7)["horizon"].to_list()
    [1, 2, 3, 4]
    """
    from ._plan import snapshot
    from .pyra._forecast._model import MIN_ROWS, PyraForecast

    horizon = _steps(horizon, "horizon", 1)
    season = _steps(season, "season", 1)
    windows = _steps(windows, "windows", 4)
    delay = _steps(delay, "delay", 0)
    if column is not None and not isinstance(column, str):
        raise ValueError("Use column='name' for one target.")
    if point not in ("forecast_a", "last", "recent", "weighted"):
        raise ValueError("point must be forecast_a, last, recent or weighted")
    data = snapshot(data)
    snap = prepare(
        data,
        task="forecast",
        entity=entity,
        time=time,
        columns=column,
        as_of=as_of,
        available_at=available_at,
    )
    if len(snap.columns) != 1 or snap.frame[snap.entity].n_unique() != 1:
        raise ValueError("Calibration requires one entity and one target column.")
    minimum = max(MIN_ROWS, 2 * season) + windows * horizon + delay
    if point in ("recent", "weighted"):
        minimum = (
            max(MIN_ROWS, 2 * season, season + horizon)
            + (windows + 8) * horizon
            + 2 * delay
        )
    if snap.frame.height < minimum:
        raise ValueError(f"Calibration requires at least {minimum} visible readings.")

    # Preserve the exact native point estimates and calendar. The native
    # single-entity range warning concerns only the bounds replaced below.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="PyraForecast: with a single entity")
        warnings.filterwarnings("ignore", message=".*has no regular step")
        out = _forecast_origins(data, snap, horizon, season)
    if out[snap.time].null_count():
        raise ValueError("Calibration requires an evenly spaced time column.")

    # Cache predictions, never inputs or labels from later origins. A nested
    # blend is fitted afresh for every historical forecast it must calibrate.
    raw = snap.frame[snap.columns[0]].cast(pl.Float64).to_numpy()
    n = len(raw)
    end = n - delay

    def vintage(stop: int) -> np.ndarray:
        if stop == n:
            return raw
        return _history(data, snap, stop)

    cache: dict[int, np.ndarray] = {}

    def candidates(stop: int) -> np.ndarray:
        if stop not in cache:
            y = vintage(stop)
            if stop == n:
                base = out["mean"].to_numpy()
            else:
                model = PyraForecast().fit([y], horizon, season)
                base = model.forecast()["mean"][0]
            seasonal = np.resize(y[-season:], horizon)
            change = y[-horizon:].mean() - y[-season - horizon : -season].mean()
            cache[stop] = np.stack(
                [base, np.full(horizon, y[-1]), seasonal, seasonal + change]
            )
        return cache[stop]

    def predict(stop: int) -> np.ndarray:
        if point == "last":
            return np.full(horizon, vintage(stop)[-1])
        if point == "forecast_a":
            if stop == n:
                return out["mean"].to_numpy()
            return (
                PyraForecast()
                .fit([vintage(stop)], horizon, season)
                .forecast()["mean"][0]
            )
        released = stop - delay
        labels = vintage(released)
        errors = [
            np.abs(candidates(t) - labels[t : t + horizon])
            for t in range(released - 8 * horizon, released, horizon)
        ]
        loss = np.mean(errors, axis=(0, 2))
        if not np.isfinite(loss).all():
            raise ValueError("Non-finite expert errors. Rescale the history.")
        choices = candidates(stop)
        if point == "recent":
            return choices[loss.argmin()]
        weight = 1.0 / np.maximum(loss, 1e-12)
        return weight @ choices / weight.sum()

    target = vintage(end)
    errors = np.empty((windows, horizon), dtype=np.float64)
    for i, origin in enumerate(range(end - windows * horizon, end, horizon)):
        errors[i] = np.abs(target[origin : origin + horizon] - predict(origin))

    if not np.isfinite(errors).all():
        raise ValueError("Calibration error is not finite. Rescale the history.")
    # One-based ceil((windows + 1) * 0.8) without floating-point rounding.
    rank = (4 * (windows + 1) + 4) // 5
    radius = np.partition(errors, rank - 1, axis=0)[rank - 1]
    mean = predict(n)
    lower, upper = mean - radius, mean + radius
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Forecast range is not finite. Rescale the history.")
    return _visible(
        out.with_columns(
            pl.Series("mean", mean),
            pl.Series("lower", lower),
            pl.Series("upper", upper),
        ),
        snap,
    )
