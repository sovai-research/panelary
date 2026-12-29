"""PyraForecast: one standing model for a panel of series."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from operator import index
from typing import Any

import numpy as np

from panelary.pyra._forecast import _members as mb
from panelary.pyra._forecast._front import FLOOR, Front, fit_front
from panelary.pyra._forecast._plan import Plan, common_part, make_plan
from panelary.pyra._forecast._ranges import Ranges, fit_ranges, guard
from panelary.pyra._forecast._weights import error_scale, fit_weights, mix

MIN_ROWS = 4  # a series, and the past of a practice window, needs this many
LOW, HIGH = 9, 89  # the 10th and 90th percentiles


class _Bank:
    """Every member of the bank, fitted on one set of histories."""

    def __init__(
        self,
        xs: list[np.ndarray],
        fronts: list[tuple[Front, np.ndarray]],
        filters: mb.Pair,
        shapes: dict[str, mb.Pair],
        h: int,
        m: int,
        plan: Plan,
    ) -> None:
        ys = [y for _, y in fronts]
        self.h, self.plan = h, plan
        self.fronts = [f for f, _ in fronts]
        self.clock = np.zeros(len(xs), dtype=np.int64)  # steps since the fit
        self.filters, self.shapes = filters, shapes
        self.steps = {k: mb.steps_fit(k, ys) for k in plan.trends if k != "drift_log"}
        self.arima = mb.arima_fit(xs, plan.cycles)
        self.cycles = {
            tag: mb.cycle_fit(xs, c)
            for tag, c in (("", plan.cycles), ("_found", plan.extra))
            if c
        }
        self.winters = {}
        if plan.holt_winters:
            self.positive = np.array([bool(np.all(x > 0)) for x in xs])
            logs = [
                np.log(x) if p else x for x, p in zip(xs, self.positive, strict=True)
            ]
            self.winters["holt_winters_log"] = mb.winters_fit(logs, m, blank=False)
            self.winters["holt_winters"] = mb.winters_fit(ys, m, blank=True)
        width = max(m, *(int(c["again"].max()) for c in self.cycles.values()), 1)
        self.tail: np.ndarray = np.full((len(xs), width), np.nan)
        for i, x in enumerate(xs):
            k = min(width, len(x))
            self.tail[i, width - k :] = x[len(x) - k :]

    def forecast(self) -> tuple[list[str], np.ndarray]:
        """The members' names and their forecasts, (series, members, steps)."""
        h, clock = self.h, self.clock
        model = mb.filters_forecast(*self.filters, h)
        if "drift_log" not in self.plan.trends:
            del model["drift_log"]
        for name, (par, sta) in self.steps.items():
            model[name] = mb.steps_forecast(par, sta, h)
        winters = {
            name: mb.winters_forecast(par, sta, clock, h)
            for name, (par, sta) in self.winters.items()
        }
        if winters:
            model["holt_winters"] = winters["holt_winters"]
        start = [p.n + t for p, t in zip(self.fronts, clock.tolist(), strict=True)]
        stacked = np.stack(list(model.values()), 1)
        data = np.stack(
            [
                p.inverse(f, t)
                for p, f, t in zip(self.fronts, stacked, start, strict=True)
            ]
        )
        done = {name: data[:, k] for k, name in enumerate(model)}

        done["arima"] = mb.arima_forecast(self.arima, len(clock), h)
        for tag in ("", "_found"):
            if tag in self.cycles:
                again, level = mb.cycle_forecast(self.cycles[tag], self.tail, clock, h)
                done["seasonal_naive" + tag] = again
                done["seasonal_level" + tag] = level
            if tag in self.shapes:
                done["shape_level" + tag] = mb.shape_forecast(
                    *self.shapes[tag], clock, h
                )
        if winters:
            f = winters["holt_winters_log"]
            grown = np.exp(np.minimum(f, 700.0))
            winters["holt_winters_log"] = np.where(self.positive[:, None], grown, f)
            winters["holt_winters"] = done.pop("holt_winters")
        for name, f in winters.items():
            ok = self.winters[name][0]["ok"][:, None]
            done[name] = np.where(ok, f, done["naive"])
        return list(done), np.stack(list(done.values()), 1)

    def step(self, x: np.ndarray, act: np.ndarray) -> None:
        """One new value for the rows in ``act``. States move, parameters do not."""
        clock = self.clock
        y = self.filters[1]["y"].copy()
        for i in np.flatnonzero(act):
            front = self.fronts[i]
            y[i] = front.forward(float(x[i]), front.n + int(clock[i]))
        mb.filters_step(*self.filters, y, act)
        for _, sta in self.steps.values():
            mb.steps_step(sta, y, act)
        mb.arima_step(self.arima, x, act)
        for par, sta in self.shapes.values():
            mb.shape_step(par, sta, clock, x, act)
        for name, (par, sta) in self.winters.items():
            z = y
            if name == "holt_winters_log":
                z = np.where(self.positive, np.log(np.maximum(x, FLOOR)), x)
            mb.winters_step(par, sta, clock, z, act)
        shifted = np.concatenate([self.tail[:, 1:], x[:, None]], 1)
        self.tail = np.where(act[:, None], shifted, self.tail)
        self.clock = clock + act


def _fit_banks(
    windows: list[list[np.ndarray]], h: int, m: int, plan: Plan
) -> list[_Bank]:
    """One bank per window. The grid searches run over all windows at once."""
    windows = [[x[-plan.keep :] for x in xs] for xs in windows]
    fronts = [fit_front(xs, h, m, plan.figures, plan.shrink) for xs in windows]
    filters = mb.filters_fit([[y for _, y in f] for f in fronts], h, plan.lags)
    every = [x for xs in windows for x in xs]
    cut = np.cumsum([0] + [len(xs) for xs in windows])
    shapes: list[dict[str, mb.Pair]] = [{} for _ in windows]
    for tag, cycles in (("", plan.cycles), ("_found", plan.extra)):
        if tag and not cycles:
            continue
        pair = mb.shape_fit(every, cycles)
        for k, out in enumerate(shapes):
            par, sta = ({n: v[cut[k] : cut[k + 1]] for n, v in d.items()} for d in pair)
            out[tag] = par, sta
    return [
        _Bank(*args, h, m, plan)
        for args in zip(windows, fronts, filters, shapes, strict=True)
    ]


class _Fitted:
    """Everything a fit leaves behind. Series are in canonical order."""

    def __init__(
        self, X: list[np.ndarray], h: int, m: int, ends: np.ndarray | None
    ) -> None:
        rows, n = len(X), np.array([len(x) for x in X])
        self.h, self.m = h, m
        self.plan = make_plan(X, h, m, ends)
        windows = self.plan.windows + 1
        has = np.stack(
            [np.ones(rows, bool)] + [n - j * h >= MIN_ROWS for j in range(1, windows)]
        )
        used = [j for j in range(windows) if has[j].any()]
        pasts = [[X[i][: n[i] - j * h] for i in np.flatnonzero(has[j])] for j in used]
        banks = _fit_banks(pasts, h, m, self.plan)
        self.bank = banks[0]
        truth, scale = np.ones((windows, rows, h)), np.ones((windows, rows))
        for j, bank in zip(used, banks, strict=True):
            self.names, f = bank.forecast()
            if j == 0:
                F = np.full((windows, *f.shape), np.nan)
            F[j, has[j]] = f
            for i in np.flatnonzero(has[j]) if j else ():
                stop = n[i] - j * h
                truth[j, i] = X[i][stop : stop + h]
                scale[j, i] = error_scale(X[i][:stop], m)
        self.w = fit_weights(F, truth, scale, has, ends)
        self.ranges: Ranges = fit_ranges(X, m, ends, F, truth, has, self.w)
        self.seen = {
            "n": n,
            "first": np.array([x[0] for x in X]),
            "last": np.array([x[-1] for x in X]),
            "max": np.array([x.max() for x in X]),
            "min": np.array([x.min() for x in X]),
        }

    def forecast(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The forecast, the same before the guards, and the members'."""
        _, F = self.bank.forecast()
        raw = mix(self.w, F)
        return guard(raw, F, self.seen, self.bank.tail, self.m), raw, F

    def step(self, x: np.ndarray, act: np.ndarray) -> None:
        self.bank.step(x, act)
        s = self.seen
        s["n"] = s["n"] + act
        s["last"] = np.where(act, x, s["last"])
        s["max"] = np.where(act, np.maximum(s["max"], x), s["max"])
        s["min"] = np.where(act, np.minimum(s["min"], x), s["min"])


def _series(values: Any, name: str) -> np.ndarray:
    x = np.array(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional, got shape {x.shape}. "
            "Pass a list with one array per series."
        )
    if not np.isfinite(x).all():
        raise ValueError(
            f"{name} has missing or infinite values. Fill them first, for example "
            "with PyraImpute, or drop them."
        )
    return x


def _at_least_one(value: Any, name: str) -> int:
    try:
        out = index(value)
    except TypeError:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from None
    if out < 1 or isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    return out


def _canonical(xs: list[np.ndarray], ends: np.ndarray | None) -> np.ndarray:
    """An order set by the contents, so that the order of the panel is irrelevant.

    With different last dates only the part common to all of them counts: a later
    value may not even move a rounding error in a series that ended before it.
    """
    keys = [
        hashlib.sha1(x.tobytes(), usedforsecurity=False).hexdigest()
        for x in common_part(xs, ends)
    ]
    return np.argsort(np.array(keys), kind="stable")


class PyraForecast:
    """Forecast many series at once, with a mean and an 80% range.

    Eleven to eighteen small classic methods (smoothing, theta, damped trend, ARIMA,
    ridge regression, seasonal repeats) forecast every series. Each also forecasts
    the last two or three stretches of ``horizon`` steps from the data before them.
    Those practice windows decide how the methods are averaged and how wide the
    range is. There is nothing to tune.

    Fitting freezes every parameter. :meth:`forecast` reads the current state, and
    :meth:`update` moves it on with new observations without a new fit.

    :func:`~panelary.pyra.forecast` does the same on a panel table.

    Notes
    -----
    **Series learn from each other, by design.** Three things are shared: the search
    for a second, longer cycle, the starting weights of the average, and the growth
    and shape of the range. Another series in the panel can therefore move a
    forecast a little. Fitting one series at a time keeps them apart, at a price:
    see the next note. The order of the series does not matter.

    **The range is a little narrow.** On the official test at
    https://nogpu.ai/d/fc the 80% range held the true value 75.7% of the time.
    That was with many series. **For a series on its own it is far too narrow**, and
    for a handful still too narrow, because a few practice windows say little about
    the errors to come.

    **Settings from the M4 competition.** For yearly, quarterly, monthly, weekly,
    daily and hourly data at that competition's horizons, a small table picks extra
    methods, how much history to read and, for ``horizon=13`` or ``14`` with
    ``season=1``, a 52- or 7-step cycle to try. The pairs of (horizon, season) are
    (6, 1), (8, 4), (18, 12), (13, 1), (14, 1) and (48, 24), plus (4, 1). These
    settings were chosen by backtests on a sample of the competition's training
    data. Any other pair takes the general path.

    With fewer than ten practice errors in the whole pool, the range is that of a
    random walk with the series' own step size.

    Leak-safety
    -----------
    A forecast reads only the values passed to :meth:`fit` and :meth:`update`. When
    series end on different dates, pass ``ends``: no value dated after a series' own
    last one then enters its forecast. Without ``ends`` all series are taken to end
    together.

    References
    ----------
    Guerrero (1993), Journal of Forecasting 12: the Box-Cox power.
    Assimakopoulos and Nikolopoulos (2000), International Journal of Forecasting
    16: theta.
    Hosking and Wallis (1987), Technometrics 29: the generalised Pareto tails.
    Schäfer and Strimmer (2005), Statistical Applications in Genetics and Molecular
    Biology 4: shrinking the correlation between steps.
    Honda (2026), arXiv:2605.07222: a level times a fixed seasonal shape.

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraForecast
    >>> t = np.arange(60)
    >>> shops = [100 + t + 10 * np.sin(2 * np.pi * t / 12) for _ in range(3)]
    >>> model = PyraForecast().fit(shops, horizon=6, season=12)
    >>> out = model.forecast()
    >>> out["mean"].shape
    (3, 6)
    >>> bool((out["lower"] <= out["upper"]).all())
    True
    """

    _names: list[Any] | None = None  # what to call the series in an error

    def fit(
        self,
        series: Sequence[Any] | np.ndarray,
        horizon: int,
        season: int = 1,
        *,
        ends: Any = None,
    ) -> PyraForecast:
        """Fit every method, the weights and the ranges.

        Parameters
        ----------
        series : sequence of 1-D arrays
            One history per series, oldest first, evenly spaced, without gaps. The
            lengths may differ. Each needs at least four values. A 2-D array is read
            as one series per row.
        horizon : int
            How many steps to forecast. The model is tuned to this horizon.
        season : int, default 1
            Steps in one season: 12 for monthly data with a yearly season, 7 for
            daily data with a weekly one. 1 means none. A longer cycle that is a
            multiple of ``season`` is looked for in the data.
        ends : sequence of int, optional
            The position of each series' last value on a calendar they all share.
            Needed when they do not end together.

        Returns
        -------
        PyraForecast
            The fitted model.
        """
        h, m = _at_least_one(horizon, "horizon"), _at_least_one(season, "season")
        xs = [_series(x, f"series[{i}]") for i, x in enumerate(series)]
        if not xs:
            raise ValueError("There is no series to forecast")
        short = [i for i, x in enumerate(xs) if len(x) < MIN_ROWS]
        if short:
            raise ValueError(
                f"Every series needs at least {MIN_ROWS} values. "
                f"Too short: {short[:5]}{' ...' if len(short) > 5 else ''}"
            )
        days = None
        if ends is not None:
            days = np.asarray(ends)
            if days.shape != (len(xs),) or days.dtype.kind not in "iu":
                raise ValueError("ends must hold one whole number per series")
            days = days.astype(np.int64)
            if days.min() == days.max():
                days = None
        order = _canonical(xs, days)
        self._order = order
        with np.errstate(all="ignore"):
            self._fitted = _Fitted(
                [xs[i] for i in order], h, m, None if days is None else days[order]
            )
        return self

    def _current(self) -> _Fitted:
        if not hasattr(self, "_fitted"):
            raise RuntimeError("Call fit before asking for a forecast")
        return self._fitted

    def _as_given(self, values: np.ndarray) -> np.ndarray:
        """Rows back in the order of the caller's series."""
        out = np.empty_like(values)
        out[self._order] = values
        bad = np.flatnonzero(~np.isfinite(out).reshape(len(out), -1).all(1))
        if len(bad):
            names = (
                [self._names[i] for i in bad[:3]] if self._names else bad[:3].tolist()
            )
            raise ValueError(
                f"The forecast of {len(bad)} series is too wide to compute, for example "
                f"{names}. A history that is flat but for rounding and then jumps, or an "
                "extreme outlier, can do that, in these series or in another. Remove or "
                "rescale it."
            )
        return out

    def forecast(self) -> dict[str, np.ndarray]:
        """The next ``horizon`` steps of every series.

        Returns
        -------
        dict of str to numpy.ndarray
            ``mean``, ``lower`` and ``upper``, each (series, horizon). The last two
            are the 10th and 90th percentiles, an 80% range.
        """
        fitted = self._current()
        with np.errstate(all="ignore"):
            mean, _, _ = fitted.forecast()
            edge = fitted.ranges.at(mean, np.array([LOW, HIGH]))
        return {
            "mean": self._as_given(mean),
            "lower": self._as_given(edge[:, 0]),
            "upper": self._as_given(edge[:, 1]),
        }

    def percentiles(self, *, total: bool = False) -> np.ndarray:
        """The 1st to 99th percentiles of every step, or of the sum of all steps.

        Parameters
        ----------
        total : bool, default False
            Give the percentiles of the sum over the horizon. They allow for the way
            errors at different steps move together.

        Returns
        -------
        numpy.ndarray
            (series, 99, horizon), or (series, 99) for the total.
        """
        fitted = self._current()
        with np.errstate(all="ignore"):
            mean, _, _ = fitted.forecast()
            made = fitted.ranges.total(mean) if total else fitted.ranges.at(mean)
        return self._as_given(made)

    def sample_paths(self, n: int, *, seed: int = 0) -> np.ndarray:
        """Draw ``n`` possible futures per series, (series, n, horizon).

        Steps of one path move together as the practice errors did.
        """
        fitted = self._current()
        n = _at_least_one(n, "n")
        with np.errstate(all="ignore"):
            mean, _, _ = fitted.forecast()
            return self._as_given(fitted.ranges.paths(mean, n, seed))

    def update(self, new: Sequence[Any]) -> PyraForecast:
        """Move on with new observations, keeping every fitted parameter.

        Parameters
        ----------
        new : sequence of 1-D arrays
            The new values of each series, in the order given to :meth:`fit`. Use an
            empty array for a series without any.

        Returns
        -------
        PyraForecast
            The same model, at its new position. Values given one at a time or all
            at once lead to the same state.
        """
        fitted = self._current()
        if len(new) != len(self._order):
            raise ValueError(
                f"update needs one array per series ({len(self._order)}), got {len(new)}"
            )
        given = [_series(v, f"new[{i}]") for i, v in enumerate(new)]
        rows = [given[i] for i in self._order]
        size = np.array([len(r) for r in rows])
        with np.errstate(all="ignore"):
            for t in range(int(size.max())):
                act = size > t
                x = fitted.seen["last"].copy()
                x[act] = [r[t] for r in rows if len(r) > t]
                fitted.step(x, act)
        return self

    def explain(self, i: int) -> dict[str, Any]:
        """How the forecast of series ``i`` is made up.

        Returns
        -------
        dict
            ``mean``, the forecast; ``members``, a dict from method to its own
            forecast; ``weights``, a dict from method to its weight at each step;
            ``guard``, what the guards against runaway forecasts added; ``box_cox``,
            the power of the transform, or None; ``seasons``, the season lengths
            taken out before the trend methods run; ``cycles``, those the seasonal
            methods use; ``practice_windows``, how many of its own the range rests on.
        """
        fitted = self._current()
        if not 0 <= i < len(self._order):
            raise IndexError(f"There are {len(self._order)} series, got {i}")
        row = int(np.flatnonzero(self._order == i)[0])
        with np.errstate(all="ignore"):
            mean, raw, F = fitted.forecast()
        w, f, front = fitted.w[row], F[row], fitted.bank.fronts[row]
        if not np.isfinite(w).all():
            # Every method was perfect, so the guard took the median of them all.
            rank = np.argsort(f, axis=0, kind="stable")
            w = np.zeros_like(f)
            for k in ((len(f) - 1) // 2, len(f) // 2):
                w[rank[k], np.arange(f.shape[1])] += 0.5
            raw = np.where(np.isfinite(raw), raw, np.sum(w * f, 0))
        plan = fitted.plan
        return {
            "mean": mean[row].copy(),
            "members": dict(zip(fitted.names, f.copy(), strict=True)),
            "weights": dict(zip(fitted.names, w.copy(), strict=True)),
            "guard": mean[row] - raw[row],
            "box_cox": front.lam,
            "seasons": [s.period for s in front.seasons],
            "cycles": sorted({*plan.cycles, *plan.extra}),
            "practice_windows": int(fitted.ranges.errors[row]),
        }
