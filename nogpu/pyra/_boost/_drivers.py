"""Find repeated numeric measurements and paired drivers on a two-step weekly cycle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._cycle import Clock
from ._history import History
from ._lags import LagForecast
from ._lazy import pd

_Pairs = dict[Any, Any] | None


def _columns(
    history: History,
    rows: Any,
    lag: LagForecast,
    groups: np.ndarray,
    ticks: np.ndarray,
    provided: _Pairs,
) -> tuple[tuple[Any, list[tuple[Any, Any]]] | None, str | None]:
    """Infer a rolling mean and time-shifted pairs from released observations."""
    v, prior, _ = lag.lags.values()
    key = ticks * len(lag.ids) + groups
    index = pd.Index(key)
    steps = index.get_indexer(
        (key[:, None] - len(lag.ids) * np.arange(7)).ravel()
    ).reshape(-1, 7)
    valid = (steps >= 0).all(axis=1)
    if valid.sum() < 32:
        return None, "need at least 32 complete seven-step windows"
    value = rows[v].to_numpy(float)
    window = value[steps[valid, ::-1]]
    mean, sd = window.mean(1), window.std(1)
    change = value - rows[prior].to_numpy(float)
    remaining: dict[Any, np.ndarray] = {}
    means = []
    for key in history.features:
        if key in lag.lags.values():
            continue
        x = rows[key].to_numpy(float, na_value=np.nan)
        if not np.isfinite(x).all():
            return None, "require finite numeric drivers"
        if np.allclose(x[valid], mean, atol=1e-12, rtol=1e-10):
            means.append(key)
            continue
        if (
            np.array_equal(x, change)
            or np.array_equal(x - x[0], ticks - ticks[0])
            or np.array_equal(x, (ticks - ticks[0] + x[0]) % 7)
            or np.allclose(x[valid], sd, atol=1e-12, rtol=1e-10)
        ):
            continue
        remaining[key] = x
    if len(means) != 1:
        return None, "need one verified seven-step mean"
    # Each pair can contain a schedule or two already observed readings.
    # The relation verifies alignment, never the true publication time.
    mask = steps[:, 2] >= 0
    before = steps[mask, 2]
    if provided is not None:
        if not isinstance(provided, dict) or not 1 <= len(provided) <= 8:
            raise ValueError("Specify one to eight pairs as {earlier: later}")
        flat = [key for pair in provided.items() for key in pair]
        if len(set(flat)) != len(flat) or not set(flat) <= set(remaining):
            raise ValueError("Specify distinct numeric driver columns")
        if any(
            not np.array_equal(remaining[x][mask], remaining[y][before])
            for x, y in provided.items()
        ):
            raise ValueError("Driver pairs do not match at a separation of two ticks")
        if set(remaining) - set(flat):
            raise ValueError("Include all drivers in driver_pairs")
        return (means[0], list(provided.items())), None
    pairs = []
    for now, x in remaining.items():
        if np.ptp(x[mask]) == 0:
            continue
        match = [
            later
            for later, y in remaining.items()
            if later != now and np.array_equal(x[mask], y[before])
        ]
        if len(match) == 1:
            pairs.append((now, match[0]))
    flat = [key for pair in pairs for key in pair]
    if not 1 <= len(pairs) <= 8 or len(set(flat)) != len(flat):
        return None, "need one to eight unambiguous paired drivers"
    if any(np.ptp(remaining[k]) for k in remaining.keys() - set(flat)):
        return None, "unpaired predictor"
    return (means[0], pairs), None


def _solve(
    gram: np.ndarray, rhs: np.ndarray, local: float
) -> tuple[np.ndarray, np.ndarray]:
    """Eliminate local offsets before solving one small pooled system."""
    d = gram.shape[1]
    penalty = np.eye(d)
    penalty[0, 0] = 0.25
    # A single factorization for each entity supplies both its response
    # and how that response changes with the common coefficient vector.
    blocks = np.linalg.solve(
        gram + local * penalty, np.concatenate([gram, rhs], axis=2)
    )
    adjust = blocks[:, :, :d]
    own = blocks[:, :, d:]
    lhs = penalty + (gram - gram @ adjust).sum(axis=0)
    shared = np.linalg.solve(lhs, (rhs - gram @ own).sum(axis=0))
    return (shared + own - adjust @ shared)[:, :, 0], shared[:, 0]


@dataclass(frozen=True)
class Drivers:
    """Weekly effects and two observations of each external predictor."""

    lag: LagForecast
    clock: Clock
    time: Any
    mean: Any
    pairs: tuple[tuple[Any, Any], ...]
    origin: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    shared: np.ndarray
    nonnegative: bool

    @classmethod
    def learn(
        cls,
        history: History,
        rows: Any,
        y: np.ndarray,
        lag: LagForecast,
        provided: _Pairs,
    ) -> tuple[Drivers | None, str | None]:
        if list(lag.lags) != [0, 1, 5]:
            return None, "require verified current, previous and five-tick lags"
        if not 2 <= len(lag.ids) <= 512:
            return None, "require 2 to 512 entities"
        clock = Clock.learn(history, rows)
        if clock is None or clock.monthly:
            return None, "need a regular weekly cycle"
        ticks = pd.factorize(
            pd.concat([rows[history.time], rows[history.known]]), sort=True
        )[0][: len(rows)]
        groups = lag.ids.get_indexer(rows[history.entity])
        count = np.bincount(groups)
        if count.min() < 21:
            return None, "need at least 21 released observations per entity"
        cols, reason = _columns(history, rows, lag, groups, ticks, provided)
        if cols is None:
            return None, reason
        mean, pairs = cols
        drivers = [k for pair in pairs for k in pair]
        raw = rows[[*lag.lags.values(), mean, *drivers]].to_numpy(float, copy=True)
        order = np.argsort(groups, kind="stable")
        sel = np.split(order, np.cumsum(count[:-1]))
        # Subtract a real observation before taking moments. For a nearly
        # constant driver, one rounding error in the raw mean can dominate
        # the standardized input. Retain the shift separately at inference.
        origin = raw[order[np.r_[0, np.cumsum(count[:-1])]], 4:].copy()
        raw[:, 4:] -= origin[groups]
        values = np.column_stack((y, raw[:, 4:]))
        center = np.stack([values[i].mean(axis=0) for i in sel])
        scale = np.stack([values[i].std(axis=0) for i in sel])
        if np.any(scale[:, 0] < 1e-10) or not np.isfinite(scale).all():
            return None, "need a varying outcome per entity"
        z = cls._matrix(raw, ticks % 7, center[groups], scale[groups])
        target = (y - center[groups, 0]) / scale[groups, 0]
        # One block per entity. Space grows linearly with entity count.
        gram = []
        rhs = []
        for i in sel:
            x = z[i]
            wt = x.T
            gram.append(wt @ x)
            rhs.append(wt @ target[i])
        beta, shared = _solve(np.stack(gram), np.stack(rhs)[:, :, None], 128.0)
        if not np.isfinite(beta).all():
            return None, "nonfinite driver coefficients"
        return cls(
            lag,
            clock,
            history.time,
            mean,
            tuple(pairs),
            origin,
            center,
            scale,
            beta,
            shared,
            bool(y.min() >= 0),
        ), None

    @staticmethod
    def _matrix(
        raw: np.ndarray, phase: np.ndarray, center: np.ndarray, scale: np.ndarray
    ) -> np.ndarray:
        x = (raw[:, :4] - center[:, 0:1]) / scale[:, 0:1]
        z = np.divide(
            raw[:, 4:] - center[:, 1:],
            scale[:, 1:],
            out=np.zeros_like(raw[:, 4:]),
            where=scale[:, 1:] >= 1e-10,
        )
        matrix: np.ndarray = np.column_stack(
            [np.ones(len(raw)), x, np.eye(7)[phase], z.clip(-5, 5)]
        )
        return matrix

    def combine(
        self, rows: Any, trees: np.ndarray | None, *, components: bool = False
    ) -> Any:
        ids = self.lag.ids.get_indexer(rows[self.lag.entity])
        phase = self.clock.positions(rows[self.time], 7)
        drivers = [k for pair in self.pairs for k in pair]
        raw = rows[[*self.lag.lags.values(), self.mean, *drivers]].to_numpy(
            float, na_value=np.nan
        )
        use = (ids >= 0) & (phase >= 0) & np.isfinite(raw).all(1)
        g = ids[use]
        selected = raw[use]
        selected[:, 4:] -= self.origin[g]
        x = self._matrix(selected, phase[use], self.center[g], self.scale[g])
        impact = x * self.beta[g] * self.scale[g, 0:1]
        estimate = np.full(len(rows), np.nan)
        estimate[use] = self.center[g, 0] + impact.sum(1)
        if self.nonnegative:
            estimate[use] = estimate[use].clip(min=0)
        if trees is None:
            if not use.all():
                raise ValueError(
                    "Driver-only predictions need known entities, finite inputs and aligned dates"
                )
            out = estimate.copy()
        else:
            out = trees.copy()
            out[use] = (1.0 - 0.45) * estimate[use] + 0.45 * trees[use]
        if not components:
            return out

        def lift(x: np.ndarray) -> np.ndarray:
            result = np.full(len(rows), np.nan)
            result[use] = x
            return result

        return {
            "center": lift(self.center[g, 0] + impact[:, 0]),
            "lag_effect": lift(impact[:, 1:5].sum(1)),
            "weekday_effect": lift(impact[:, 5:12].sum(1)),
            "driver_effect": lift(impact[:, 12:].sum(1)),
            "driver_forecast": estimate,
            "trees": trees if trees is not None else np.full(len(rows), np.nan),
            "tree_weight": np.where(use, 0.45 if trees is not None else 0.0, 1.0),
            "prediction": out,
        }
