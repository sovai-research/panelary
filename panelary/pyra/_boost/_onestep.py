"""A pooled forecast of the next reading, when each decision reveals the last one."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from panelary.pyra._boost._history import History
from panelary.pyra._boost._input import numbers
from panelary.pyra._boost._lazy import pd


def aligned(
    history: History, rows: Any, y: np.ndarray
) -> tuple[Any, Any, np.ndarray] | None:
    """The panel as one entity by date matrix, if it is a complete grid.

    Each decision must reveal the preceding outcome, and one feature must repeat
    it. Returns the entities, that feature and the matrix of levels.
    """
    if len(rows) < 48 or len(rows) > 500_000:
        return None
    ids = pd.Index(rows[history.entity].unique())
    m = len(ids)
    if not 3 <= m <= 1024 or len(rows) % m or len(rows) // m < 9:
        return None
    # History.training sorts by decision then entity and checks key uniqueness.
    recent = rows.tail(384 * m)
    order = ids.get_indexer(recent[history.entity]).reshape(-1, m)
    if not np.all(order == np.arange(m)):
        return None
    times = pd.Index(recent[history.time].unique())
    if len(times) * m != len(recent):
        return None
    dates = times.append(pd.Index([history.as_of]))
    releases = dates.get_indexer(recent[history.known]).reshape(-1, m)
    if not np.all(releases == np.arange(1, len(dates))[:, None]):
        return None
    target = y[-len(recent) :].reshape(-1, m).T
    if np.ptp(target) == 0:
        return None
    for key in history.features:
        if not pd.api.types.is_numeric_dtype(recent[key]):
            continue
        level = numbers(recent[key]).reshape(-1, m).T
        if np.isfinite(level).all() and np.array_equal(level[:, 1:], target[:, :-1]):
            return ids, key, np.column_stack([level[:, 0], target])
    return None


def pooled_change(z: np.ndarray, *, balanced: bool = False) -> tuple[np.ndarray, int]:
    """Forecast the next column of ``z`` from up to 28 recent changes.

    One ridge equation is shared by every row, after dividing each row's changes
    by their root mean square. ``balanced`` moves that scale halfway, in logs,
    toward the median of the panel.
    """
    d = np.diff(z, axis=1)
    lag = min(28, d.shape[1] // 3)
    # Divide before squaring to avoid overflow for large measurement units.
    peak = np.max(abs(d), axis=1, keepdims=True)
    peaked = np.divide(d, peak, out=np.zeros_like(d), where=peak != 0)
    scale = peak * np.sqrt(np.mean(peaked**2, axis=1, keepdims=True))
    if balanced and np.any(scale):
        # A geometric mean gives a large series more influence than full
        # normalization without letting its squared scale dominate the fit.
        typical = np.median(scale[scale > 0])
        scale = np.sqrt(scale) * np.sqrt(typical)
    scaled = np.divide(d, scale, out=np.zeros_like(d), where=scale != 0)
    windows = sliding_window_view(scaled, lag, axis=1)[:, :, ::-1]
    a = np.empty((len(z), windows.shape[1], lag + 1))
    a[:, :, :lag] = windows
    a[:, :, -1] = 0.4
    x = a[:, :-1, :]
    prior = x.transpose(0, 2, 1)
    gram = (prior @ x).sum(axis=0)
    target = (prior @ scaled[:, lag:, None]).sum(axis=0)
    gram.flat[:: lag + 2] += 10.0
    beta = np.linalg.solve(gram, target[:, 0])
    # A constant series must stay flat even in the presence of global drift.
    return z[:, -1] + scale[:, 0] * (a[:, -1] @ beta), lag


def _rms(x: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(x), axis=1, keepdims=True)
    normalized = np.divide(x, peak, out=np.zeros_like(x), where=peak > 0)
    out: np.ndarray = peak * np.sqrt(np.mean(normalized**2, axis=1, keepdims=True))
    return out


def _solve(
    data: np.ndarray,
    length: int,
    lag: int,
    origin: np.ndarray,
    scale: np.ndarray,
    count: int,
) -> np.ndarray:
    """Fit one lag equation on ``length`` columns and predict the next ``count``."""
    u = np.divide(data, scale, out=np.zeros_like(data), where=scale > 0)
    width = lag + 2
    windows = sliding_window_view(u[:, :length], lag + 1, axis=1)
    # Reuse the same tile for every series block. At most 2 MiB of doubles.
    block = min(len(data), max(1, 262144 // ((length - lag) * width)))
    tile = np.empty((block, length - lag, width))
    gram = np.zeros((width, width))
    for i in range(0, len(data), block):
        w = windows[i : i + block]
        a = tile[: len(w)]
        a[:, :, :lag] = w[:, :, :-1]
        a[:, :, lag] = 0.4
        a[:, :, -1] = w[:, :, -1]
        flat = a.reshape(-1, width)
        gram += flat.T @ flat
    gram.flat[:: width + 1] += 10
    coef = np.linalg.solve(gram[:-1, :-1], gram[:-1, -1])
    # Predict each holdout date with the preceding observed values. For the final
    # forecast the input ends at length, so its label is never materialized.
    query = sliding_window_view(u[:, length - lag : length + count - 1], lag, axis=1)
    out: np.ndarray = origin + scale * (query @ coef[:-1] + 0.4 * coef[-1])
    return out


def level_and_change(
    z: np.ndarray, length: int, lag: int, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Forecast levels and changes, both fitted on the first ``length`` columns."""
    delta = np.diff(z, axis=1)
    rms = _rms(delta[:, : length - 1])
    start = z[:, length - 1 : length + count - 1]
    change = _solve(delta, length - 1, lag, start, rms, count)
    mean = z[:, :length].mean(axis=1, keepdims=True)
    centered = z - mean
    spread = _rms(centered[:, :length])
    if np.any(spread):
        spread = np.sqrt(spread) * np.sqrt(np.median(spread[spread > 0]))
    level = _solve(centered, length, lag, mean, spread, count)
    return level, change


def _computed(*results: Any) -> None:
    """Stop when a result overflowed.

    The numbers are checked, and not NumPy's floating point flags: NumPy 2.0 to
    2.2 on recent Macs raises those for matrix products that are fine.
    """
    if not all(np.isfinite(x).all() for x in results):
        raise FloatingPointError(
            "The history is too large to forecast the next step in floating point. "
            "Divide the target and its anchor by a constant."
        )


def paired(z: np.ndarray) -> tuple[np.ndarray, int, int, float]:
    """Mix the two forecasts by their errors on up to 50 later dates.

    Returns the forecast, the number of lags, the number of holdout dates and
    the share of the change forecast.
    """
    size = z.shape[1]
    holdout = min(size // 3, 50)
    length = size - holdout
    lag = min(28, (length - 1) // 2)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        level, change = level_and_change(z, length, lag, holdout)
        _computed(level, change)
        diff = change - level
        residual = z[:, length:] - level
        # Minimize ||residual - share * diff||^2 on [0, 1]. Common rescaling leaves
        # the optimum intact even for very large or very small units.
        peak = max(np.max(abs(diff)), np.max(abs(residual)))
        if peak > 0:
            diff /= peak
            residual /= peak
        denom = np.sum(diff * diff)
        share = float(np.clip(np.sum(diff * residual) / denom, 0, 1)) if denom else 0.0
        level, change = level_and_change(z, size, lag, 1)
        forecast = level + share * (change - level)
        _computed(share, forecast)
        return forecast[:, 0], lag, holdout, share


@dataclass
class Autoregression:
    """The pooled forecast at the cutoff, and how it is mixed with the trees."""

    ids: Any
    column: Any
    last: np.ndarray
    prediction: np.ndarray
    lags: int
    weight: float = 0.30
    balanced: bool = False
    validation_dates: int = 0
    change_share: float | None = None

    @property
    def median_fraction(self) -> float:
        if self.balanced:
            return 0.5
        return 0.25 if self.validation_dates else 0.0

    @classmethod
    def learn(
        cls,
        history: History,
        rows: Any,
        y: np.ndarray,
        *,
        balanced: bool = False,
        choose: bool = False,
    ) -> Autoregression | None:
        match = aligned(history, rows, y)
        if match is None:
            return None
        ids, key, z = match
        last = z[:, -1].copy()
        if choose:
            result, lags, holdout, share = paired(z)
            return cls(
                ids,
                key,
                last,
                result,
                lags,
                0.35,
                validation_dates=holdout,
                change_share=share,
            )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            prediction, lags = pooled_change(z, balanced=balanced)
        _computed(prediction)
        weight = 0.4 if balanced else 0.3
        return cls(ids, key, last, prediction, lags, weight, balanced)

    def combine(self, history: History, rows: Any, raw: np.ndarray) -> np.ndarray:
        """A frozen one-step estimate must never be reused after a new observation."""
        ids = self.ids.get_indexer(rows[history.entity])
        level = numbers(rows[self.column])
        times = history.dates(rows)[history.time]
        use = (times == history.as_of).to_numpy() & (ids >= 0)
        use &= level == self.last[ids]
        result = raw.copy()
        proposed = self.prediction[ids[use]]
        if self.median_fraction:
            # The median is the latest observation projected onto the interval
            # between the two forecasts. No sorting is needed.
            tree = raw[use]
            middle = np.clip(
                level[use], np.minimum(tree, proposed), np.maximum(tree, proposed)
            )
            frac = self.median_fraction
            proposed = (1 - frac) * proposed + frac * middle
        result[use] += self.weight * (proposed - raw[use])
        return result
