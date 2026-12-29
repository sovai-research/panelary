"""Changes that recur at the same point of a cycle, such as a month of the year."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from panelary.pyra._boost._history import History
from panelary.pyra._boost._input import numbers
from panelary.pyra._boost._lags import LagForecast
from panelary.pyra._boost._lazy import pd


@dataclass(frozen=True)
class Clock:
    """An evenly spaced clock, or the same day (or end) of every month."""

    origin: Any
    step: Any
    monthly: bool = False
    month_end: bool = False

    @staticmethod
    def learn(history: History, rows: Any) -> Clock | None:
        ticks = pd.concat([rows[history.time], rows[history.known]]).unique()
        grid = pd.Index(ticks).sort_values()
        if history.date_clock:
            # Use civil dates so a change of daylight saving does not break a week.
            grid = pd.DatetimeIndex(grid).tz_localize(None)
            first = grid[0]
            month = grid.year * 12 + grid.month
            same_day = grid.is_month_end.all() or (grid.day == first.day).all()
            same_time = ((grid - grid.normalize()) == first - first.normalize()).all()
            if same_day and same_time and (np.diff(month) == 1).all():
                return Clock(first, None, True, bool(grid.is_month_end.all()))
            steps = grid[1:] - grid[:-1]
            if steps[0] > pd.Timedelta(0) and (steps == steps[0]).all():
                return Clock(first, steps[0])
            return None
        values = grid.to_numpy(float)
        if np.isfinite(values).all():
            step = values[1] - values[0]
            if step > 0 and np.allclose(
                (values - values[0]) / step, np.arange(len(values)), rtol=0, atol=1e-7
            ):
                return Clock(values[0], step)
        return None

    def positions(self, dates: Any, period: int) -> np.ndarray:
        """The place of each date in the cycle, or -1 when it is off the clock."""
        if isinstance(self.origin, pd.Timestamp):
            t = pd.DatetimeIndex(dates).tz_localize(None)
            if self.monthly:
                d = self.origin
                on = t.is_month_end if self.month_end else t.day == d.day
                on = on & ((t - t.normalize()) == d - d.normalize())
                phase = (12 * (t.year - d.year) + t.month - d.month) % period
                return np.where(on, phase, -1)
            ticks = np.asarray((t - self.origin) / self.step)
        else:
            if not pd.api.types.is_numeric_dtype(dates):
                raise ValueError("Use a numeric decision clock")
            ticks = (dates.to_numpy(float) - self.origin) / self.step
        rounded = np.rint(ticks)
        ok = np.isfinite(ticks) & (np.abs(ticks - rounded) < 1e-7)
        out: np.ndarray = np.where(ok, rounded % period, -1).astype(np.int64)
        return out


def automatic_reason(history: History, rows: Any, lag: LagForecast) -> str | None:
    """Why ``stabilize="auto"`` must keep the trees, or None when it may skip them.

    Skipping is allowed only if every feature is derived from the released
    history, so that no other column could carry a signal.
    """
    if list(lag.lags) != [0, 1, 10]:
        return "automatic weighted changes require current, preceding and ten-tick lags"
    if len(lag.ids) < 9:
        return "automatic weighted changes require at least nine entities"
    extras = [key for key in history.features if key not in lag.lags.values()]
    if not extras:
        return None
    # Ranks here follow the decision and release grid verified by LagForecast.
    clock = pd.concat([rows[history.time], rows[history.known]])
    times, _ = pd.factorize(clock, sort=True)
    t = times[: len(rows)]
    v = rows[lag.lags[0]].to_numpy(float)
    previous = rows[lag.lags[1]].to_numpy(float)
    remaining = []
    for key in extras:
        a = numbers(rows[key])
        if not np.isfinite(a).all():
            return "unverified predictor"
        if np.array_equal(a, v - previous) or np.array_equal(a - a[0], t - t[0]):
            continue
        if np.array_equal(a, (t - t[0] + a[0]) % 12):
            continue
        remaining.append(a)
    if not remaining:
        return None
    # Check every available full year. Reject gaps and windows crossing entity
    # boundaries. Only use the released part of the input table.
    ids = lag.ids.get_indexer(rows[history.entity])
    order = np.argsort(ids, kind="stable")
    start, end = order[:-11], order[11:]
    valid = (ids[start] == ids[end]) & (t[end] - t[start] == 11)
    take = end[valid]
    if len(take) < 12 or len(np.unique(ids[take])) != len(lag.ids):
        return "insufficient history to verify rolling predictors"
    windows = np.lib.stride_tricks.sliding_window_view(v[order], 12)
    stats = windows.mean(axis=1)[valid], windows.std(axis=1)[valid]
    if any(
        not any(np.allclose(a[take], stat, rtol=1e-10, atol=1e-12) for stat in stats)
        for a in remaining
    ):
        return "unverified predictor"
    return None


@dataclass(frozen=True)
class BoundedChange:
    """A seasonal change in which large shocks count for less."""

    changes: np.ndarray
    slopes: np.ndarray
    concentration: float
    skip: bool
    latest: np.ndarray

    @classmethod
    def learn(
        cls,
        dates: Any,
        cell: np.ndarray,
        use: np.ndarray,
        d: np.ndarray,
        units: np.ndarray,
        largest: float,
        weight: float,
        groups: np.ndarray,
        labels: np.ndarray,
    ) -> BoundedChange:
        # d contains changes as fractions of the largest absolute difference. First
        # limit the contribution of a single shock to its seasonal mean.
        y = d[:, -1] / units
        prior = np.maximum(1.0, np.abs(y)) ** -2
        total = np.bincount(cell, prior * d[:, -1])
        count = np.bincount(cell, prior)
        pos = cell[use]
        deleted = np.zeros(len(d))
        deleted[use] = (total[pos] - prior[use] * d[use, -1]) / (
            count[pos] - prior[use]
        )
        # Scale predictors for leverage only. Fit the original variables so the
        # returned coefficients apply in each entity's own units.
        x = np.column_stack((d[:, :2], deleted)) / units[:, None]
        scale = np.maximum(np.sqrt((x * x).mean(axis=0)), 1e-10)
        influence = np.maximum(np.abs(y), np.max(np.abs(x) / scale, axis=1))
        final = use / np.maximum(1.0, influence)
        normal = x.T @ (x * final[:, None])
        rhs = x.T @ (final * y)
        penalty = 0.05 * np.maximum(normal.diagonal(), 0.001 * ((final * y) @ y))
        slopes = np.linalg.solve(normal + np.diag(penalty), rhs)

        # Earlier errors shared by many entities on one date count together.
        times, _ = pd.factorize(dates)
        energy = np.bincount(times, y * y)
        concentration = np.partition(energy, -3)[-3:].sum() / energy.sum()
        changes = (total / count) * largest
        if not np.isfinite(slopes).all() or not np.isfinite(changes).all():
            raise ValueError("Nonfinite weighted changes")
        # Rows arrive in release order. Keep a known level for incomplete future
        # rows that cannot fall back on a fitted booster.
        latest = np.zeros(groups.max() + 1, dtype=np.intp)
        np.maximum.at(latest, groups, np.arange(len(groups)))
        return cls(
            changes,
            slopes,
            float(concentration),
            bool(weight > 0.4 and concentration < 0.5),
            labels[latest].copy(),
        )


@dataclass(frozen=True)
class Calendar:
    """The shared lag forecast, moved toward each entity's usual seasonal change."""

    lag: LagForecast
    clock: Clock
    time: Any
    period: int
    cells: Any
    changes: np.ndarray
    weight: float
    repeats: int
    bounded: BoundedChange | None = None

    @classmethod
    def learn(
        cls,
        history: History,
        rows: Any,
        y: np.ndarray,
        lag: LagForecast,
        *,
        robust: bool = False,
    ) -> tuple[Calendar | None, str | None]:
        """Return the calendar, or None and the reason it does not apply."""
        period = max(lag.lags) + 2
        if period < 7:
            return None, "requires a cycle of at least seven ticks"
        clock = Clock.learn(history, rows)
        if clock is None:
            return None, "irregular training clock"
        groups = lag.ids.get_indexer(rows[history.entity])
        phases = clock.positions(rows[history.time], period)
        if (phases < 0).any() or (groups < 0).any():
            return None, "unrecognized training position"
        # Work only on occupied cells, even for short histories of many entities.
        cell, keys = pd.factorize(groups * period + phases)
        count = np.bincount(cell)
        use = count[cell] > 1
        if use.sum() < 6:
            return None, "too few repeated positions"
        x = rows[list(lag.lags.values())].to_numpy(float)
        delta = np.column_stack((x[:, 1:], y)) - x[:, :1]
        largest = abs(delta).max()
        delta /= largest
        target = delta[:, -1]
        shared = delta[:, :-1] @ lag.beta
        units = np.sqrt(np.bincount(groups, target**2) / np.bincount(groups))
        units = np.maximum(units, 1e-7 * units.max())
        total = np.bincount(cell, target)
        # Remove the row itself from its own historical mean in constant time.
        position = cell[use]
        deleted = (total[position] - target[use]) / (count[position] - 1)
        scale = units[groups[use]]
        shift = (deleted - shared[use]) / scale
        residual = (target[use] - shared[use]) / scale
        norm = shift @ shift
        weight = float(np.clip((shift @ residual) / norm, 0, 1)) if norm else 0.0
        typical = (total / count) * largest
        if not np.isfinite(typical).all() or not np.isfinite(weight):
            return None, "nonfinite calendar change"
        bounded = None
        if robust:
            if list(lag.lags) != [0, 1, period - 2]:
                return (
                    None,
                    "requires the current, preceding and prior seasonal observations",
                )
            try:
                bounded = BoundedChange.learn(
                    rows[history.time],
                    cell,
                    use,
                    delta,
                    units[groups],
                    largest,
                    weight,
                    groups,
                    y,
                )
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return None, "unable to fit weighted changes"
        return cls(
            lag,
            clock,
            history.time,
            period,
            pd.Index(keys),
            typical,
            weight,
            int(use.sum()),
            bounded,
        ), None

    def info(self) -> dict[str, Any]:
        info = self.lag.info() | {
            "cycle_period": self.period,
            "cycle_weight": self.weight,
            "cycle_positions": len(self.cells),
            "cycle_repeated_rows": self.repeats,
        }
        if self.bounded is not None:
            info.update(
                robust_coefficients=self.bounded.slopes.tolist(),
                shock_share=self.bounded.concentration,
                skipped_trees=self.bounded.skip,
            )
        return info

    def combine(
        self, rows: Any, tree: np.ndarray | None = None, *, components: bool = False
    ) -> Any:
        """Forecast each row, and mix in the trees when they were fitted."""
        lag, bounded = self.lag, self.bounded
        g = lag.ids.get_indexer(rows[lag.entity])
        phase = self.clock.positions(rows[self.time], self.period)
        group = self.cells.get_indexer(g * self.period + phase)
        # A missing phase must never alias the previous entity's last position.
        repeated = (group >= 0) & (phase >= 0) & (g >= 0)
        x = numbers(rows[list(lag.lags.values())])
        shared = ((x[:, 1:] - x[:, :1]) * lag.beta).sum(axis=1)
        typical = np.full(len(rows), np.nan)
        typical[repeated] = self.changes[group[repeated]]
        change = shared.copy()
        change[repeated] += self.weight * (typical[repeated] - shared[repeated])
        ref = x[:, 0] + change
        scale = np.where(g >= 0, 2 * lag.residual[g], np.nan)
        used = np.isfinite(ref)
        if bounded is not None and bounded.skip:
            tree = None
        if tree is None:
            out = ref.copy()
            if not used.all():
                if bounded is None:
                    raise ValueError(
                        "Calendar-only forecasts require finite lag inputs"
                    )
                # Prefer observations supplied at prediction, newest first.
                last = bounded.latest
                fill = np.where(g >= 0, last[g], np.median(last))
                for column in x.T[::-1]:
                    fill = np.where(np.isfinite(column), column, fill)
                out[~used] = fill[~used]
            weight = np.zeros(len(ref))
        else:
            used &= np.isfinite(scale)
            out = tree.copy()
            gap = tree[used] - ref[used]
            s = scale[used]
            norm = np.hypot(gap, s)
            weight = np.ones(len(ref))
            kept = np.divide(s, norm, out=np.zeros_like(s), where=norm > 0)
            weight[used] = 0.5 * kept**2
            out[used] = ref[used] + weight[used] * gap
        extra: dict[str, np.ndarray] = {}
        if bounded is not None:
            chosen = repeated & used
            weighted = np.full(len(rows), np.nan)
            weighted[chosen] = bounded.changes[group[chosen]]
            b = bounded.slopes
            current = x[:, 0]
            estimate = (
                current
                + b[0] * (x[:, 1] - current)
                + b[1] * (x[:, 2] - current)
                + b[2] * weighted
            )
            out[chosen] = 0.5 * out[chosen] + 0.5 * estimate[chosen]
            weight[chosen] *= 0.5
            extra = {
                "fallback": ~used,
                "robust_change": weighted,
                "robust_forecast": estimate,
                "robust_weight": np.where(chosen, 0.5, 0.0),
            }
        if not components:
            return out
        return dict(
            **extra,
            trees=tree if tree is not None else np.full(len(rows), np.nan),
            lag_forecast=np.where(used, ref, np.nan),
            lag_scale=np.where(used, scale, np.nan),
            tree_weight=weight,
            shared_change=shared,
            cycle_change=typical,
            cycle_weight=np.where(repeated & used, self.weight, 0.0),
            prediction=out,
        )
