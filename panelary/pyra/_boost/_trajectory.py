"""Weigh several one-step forecasts by their mistakes on later, released dates."""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary.pyra._boost._dynamics import Bank, Dynamics, lags, observation
from panelary.pyra._boost._history import History
from panelary.pyra._boost._input import numbers
from panelary.pyra._boost._lazy import catboost, distance, linalg, pd
from panelary.pyra._boost._smooth import column_scales


def _kernel(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d = distance.cdist(x, centers)
    out: np.ndarray = 0.5 * (np.exp(-d) + np.exp(-0.5 * d**2))
    return out


class Shapes(Dynamics):
    """Adds the recent trend, and a curve through similar recent changes.

    The curve uses at most 160 reference rows, so a long history stays affordable.
    """

    names = (*Dynamics.names, "trend", "neighbors")

    def __init__(self, smoothing: str) -> None:
        self.smoothing = smoothing

    def _learn(self, z: np.ndarray, target: np.ndarray, blended: np.ndarray) -> None:
        super()._learn(z, target, blended)
        self.axes = np.ones(z.shape[1])
        self.refs = np.empty((0, z.shape[1]))
        if self.smoothing == "none":
            return
        if self.smoothing != "uniform":
            # Attribute squared leaf magnitudes to both split columns.
            score = np.sum(self.direct.values**2, axis=1)
            gain = np.bincount(
                self.direct.features.ravel(),
                weights=np.repeat(score, 2),
                minlength=z.shape[1],
            )
            self.axes = column_scales(gain, len(z), full=self.smoothing == "weighted")
        self.location = z.mean(0)
        self.widths = np.maximum(z.std(0), 0.15)
        u = self._transform(z)
        idx = np.linspace(0, len(z) - 1, min(160, len(z)), dtype=int)
        self.refs = u[idx]
        self.baseline = float(target.mean())
        # A centered Nystrom ridge fit. Accumulate sufficient statistics in chunks,
        # so the temporary feature matrix has at most 2048 rows.
        system = 0.2 * _kernel(self.refs, self.refs)
        system.flat[:: len(idx) + 1] += 1e-6
        total = np.zeros(len(idx))
        rhs = np.zeros(len(idx))
        for start in range(0, len(u), 2048):
            batch = slice(start, start + 2048)
            phi = _kernel(u[batch], self.refs)
            total += phi.sum(0)
            system += phi.T @ phi
            rhs += phi.T @ (target[batch] - self.baseline)
        system -= np.outer(total, total) / len(z)
        self.coef = linalg.cho_solve(linalg.cho_factor(system), rhs)
        self.baseline -= (total / len(z)) @ self.coef

    def _transform(self, z: np.ndarray) -> np.ndarray:
        standard = np.clip((z - self.location) / self.widths, -5, 5)
        out: np.ndarray = standard * self.axes / np.sqrt(z.shape[1])
        return out

    def _changes(
        self,
        z: np.ndarray,
        g: np.ndarray,
        extra: np.ndarray,
        hz: np.ndarray,
        a: np.ndarray,
        units: np.ndarray,
    ) -> np.ndarray:
        base = super()._changes(z, g, extra, hz, a, units)
        # The last three changes telescope to one difference when available.
        steps = np.isfinite(hz[:, :3]).sum(1)
        earlier = hz[np.arange(len(z)), np.maximum(steps - 1, 0)]
        trend = np.where(steps, (a - earlier) / units / np.maximum(steps, 1), 0)
        if self.smoothing == "none":
            return np.column_stack([base, trend])
        prediction = np.empty(len(z))
        for start in range(0, len(z), 2048):
            batch = slice(start, start + 2048)
            phi = _kernel(self._transform(z[batch]), self.refs)
            prediction[batch] = self.baseline + np.einsum("ij,j->i", phi, self.coef)
        return np.column_stack([base, trend, prediction])


def _simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto nonnegative weights that sum to one."""
    ordered = np.sort(v)[::-1]
    threshold = (ordered.cumsum() - 1) / np.arange(1, len(v) + 1)
    out: np.ndarray = np.maximum(v - threshold[ordered > threshold][-1], 0)
    return out


def _descend(gram: np.ndarray, prior: np.ndarray, penalty: float) -> np.ndarray:
    """Accelerated projected gradient for one small convex combination."""
    gram.flat[:: len(gram) + 1] += penalty
    step = 1.0 / np.linalg.eigvalsh(gram)[-1]
    w = v = prior
    for j in range(96):
        new = _simplex(v - step * (gram @ v - penalty * prior))
        v, w = new + j / (j + 3) * (new - w), new
    return w


def mix(validation: np.ndarray, response: np.ndarray, ids: Any, dates: int) -> Any:
    """Fit one convex combination to earlier, whole-date forecast errors."""
    codes, levels = pd.factorize(ids)
    err = validation - response[:, None]
    # Normalize locally. A volatile high-volume entity must not dominate all of the
    # others. Scale before squaring to preserve small units.
    largest = np.zeros(len(levels))
    np.maximum.at(largest, codes, np.max(np.abs(err), axis=1))
    err /= np.where(largest > 0, largest, 1.0)[codes, None]
    power = np.bincount(codes, weights=np.square(err).mean(1))
    norm = np.sqrt(power / np.bincount(codes))
    err /= np.where(norm > 0, norm, 1.0)[codes, None]
    gram = err.T @ err / len(err)
    prior = np.array([0.10, 0.18, 0.18, 0.21, 0.18, 0.0, 0.0, 0.03, 0.12])[: len(gram)]
    prior /= prior.sum()
    return _descend(gram, prior, 0.02 + 0.32 / np.sqrt(dates * len(levels)))


class Trajectory:
    """One combination of the forecasts of :class:`Shapes`, shared by all entities."""

    model: Any
    mix: np.ndarray
    weight: float
    dates: int

    def __init__(self, result: Bank) -> None:
        self.model = result.model
        self.dates = len(pd.unique(result.times))
        self.mix = mix(result.forecasts, result.response, result.ids, self.dates)
        self.weight = float(1 - self.mix[0])
        self.weights: dict[Any, float] = {}

    def details(self) -> dict[str, Any]:
        names = self.model.names[: len(self.mix)]
        return {
            "smoothing": self.model.smoothing,
            "trajectory_weights": dict(zip(names, self.mix.tolist(), strict=True)),
            "reference_rows": len(self.model.refs),
            "trajectory_axes": self.model.axes.tolist(),
        }

    def predict(self, hist: History, rows: Any, x: Any) -> np.ndarray:
        p = self.model.predict(hist, rows, x)
        out: np.ndarray = p[:, 0] + np.einsum("ij,j->i", p - p[:, :1], self.mix)
        return out


class Changes(Shapes):
    """Adds CatBoost on raw changes, proportional growth and the mean change."""

    names = (*Shapes.names, "change_trees", "growth", "mean_change")

    def __init__(self, seed: int, threads: int) -> None:
        super().__init__("auto")
        self.seed = seed
        self.threads = threads

    def _matrix(self, x: Any) -> np.ndarray:
        return numbers(x[[self.level, *self.features]])

    def fit(
        self, hist: History, rows: Any, x: Any, y: np.ndarray, features: Any, level: Any
    ) -> Changes:
        super().fit(hist, rows, x, y, features, level)
        design = self._matrix(x)
        current = design[:, 0]
        delta = y - current
        self.booster: Any = None
        self.average = float(delta.mean())
        if np.ptp(delta) > 0 and any(
            np.ptp(col[np.isfinite(col)]) > 0
            for col in design.T
            if np.isfinite(col).any()
        ):
            self.booster = catboost.CatBoostRegressor(
                iterations=240,
                depth=5,
                learning_rate=0.065,
                thread_count=self.threads,
                random_seed=self.seed,
                has_time=True,
                verbose=False,
                allow_writing_files=False,
            )
            self.booster.fit(design, delta)
        # Estimate proportional change with a bounded influence per series.
        group = self.groups.get_indexer(rows[hist.entity])
        a = np.clip(current / self.scale[group], -50, 50)
        effect = np.bincount(group, weights=a * delta / self.scale[group])
        energy = np.bincount(group, weights=a**2)
        avg = effect.sum() / (energy.sum() + 1)
        pull = 8 * energy / np.maximum(1, np.bincount(group))
        self.growth = np.r_[(effect + pull * avg) / (energy + pull + 1), avg]
        # Mean observed one-step change of each training series.
        count = np.bincount(group)
        self.mean_change = np.r_[np.bincount(group, weights=delta) / count, 0.0]
        return self

    def predict(self, hist: History, rows: Any, x: Any) -> np.ndarray:
        base = super().predict(hist, rows, x)
        ids = self.groups.get_indexer(rows[hist.entity])
        current = base[:, 0]
        change = (
            self.average
            if self.booster is None
            else self.booster.predict(self._matrix(x), thread_count=self.threads)
        )
        cold = np.maximum(self.fallback, 0.1 * np.abs(current))
        scale = np.where(ids >= 0, self.scale[ids], cold)
        growth = np.clip(current / scale, -50, 50) * self.growth[ids]
        return np.column_stack(
            [
                base,
                current + change,
                current + np.clip(growth, -3, 3) * scale,
                current + self.mean_change[ids],
            ]
        )


def covariance(errors: np.ndarray, groups: Any) -> np.ndarray:
    """Equal group influence after normalizing by each group's RMS error."""
    codes, labels = pd.factorize(groups)
    high = np.zeros(len(labels))
    np.maximum.at(high, codes, np.abs(errors).max(1))
    scaled = errors / np.where(high > 0, high, 1.0)[codes, None]
    power = np.bincount(codes, weights=np.square(scaled).mean(1))
    scaled /= np.sqrt(np.where(power > 0, power, 1.0))[codes, None]
    out: np.ndarray = scaled.T @ scaled / len(labels)
    return out


def combination(
    validation: np.ndarray, response: np.ndarray, ids: Any, time: Any
) -> np.ndarray:
    """Weights for the twelve forecasts of :class:`Changes`."""
    errors = validation - response[:, None]
    # Weight both the aggregate loss on each date and the normalized loss within
    # each series. Very large series can otherwise dominate every date.
    gram = 0.65 * covariance(errors, time) + 0.35 * covariance(errors, ids)
    prior = np.array(
        [0.18, 0.08, 0.08, 0.10, 0.12, 0.04, 0.0, 0.02, 0.08, 0.20, 0.06, 0.04]
    )
    strength = (
        0.025 + 0.24 / np.sqrt(len(pd.unique(time))) + 1.0 / np.sqrt(len(response))
    )
    return _descend(gram, prior, strength)


def _replay(
    hist: History, rows: Any, x: Any
) -> tuple[Any, np.ndarray, np.ndarray, Any] | None:
    """The first holdout date, the rows before it, the rows after, and the level."""
    dates = rows[hist.time].unique()
    if len(dates) < 3 or len(rows) < 48 or len(hist.features) > 32:
        return None
    start = dates[-min(60, max(1, len(dates) // 3))]
    fit = (rows[hist.time] < start) & (rows[hist.known] <= start)
    val = rows[hist.time] >= start
    if fit.sum() < 32 or val.sum() < 12:
        return None
    level = observation(x.loc[fit], hist.features)
    if level is None or not np.isfinite(numbers(x[level])).all():
        return None
    return start, fit, val, level


class Combined(Trajectory):
    """``combination="panels"``: twelve forecasts under one set of weights."""

    checks: int
    probe_rounds: int

    @classmethod
    def learn(
        cls, hist: History, rows: Any, x: Any, y: np.ndarray, seed: int, threads: int
    ) -> Combined | None:
        split = _replay(hist, rows, x)
        if split is None:
            return None
        _, fit, val, level = split
        times = rows[hist.time]
        probe = Changes(seed, threads).fit(
            hist, rows.loc[fit], x.loc[fit], y[fit], hist.features, level
        )
        forecasts = probe.predict(hist, rows.loc[val], x.loc[val])
        self = cls.__new__(cls)
        self.dates = int(times.loc[val].nunique())
        ids = rows.loc[val, hist.entity]
        self.mix = combination(forecasts, y[val], ids, times.loc[val])
        self.model = Changes(seed, threads).fit(hist, rows, x, y, hist.features, level)
        self.weight = float(1 - self.mix[0])
        self.weights = {}
        self.checks = int(val.sum())
        self.probe_rounds = 64 + _rounds(probe)
        return self

    def details(self) -> dict[str, Any]:
        booster = self.model.booster
        return {
            "trajectory_weights": dict(
                zip(self.model.names, self.mix.tolist(), strict=True)
            ),
            "reference_rows": len(self.model.refs),
            "checks": self.checks,
            "auxiliary_iterations": self.probe_rounds,
            "iterations": 64 + _rounds(self.model),
            "backend": "numpy histograms"
            + (" + CatBoost CPU" if booster is not None else ""),
            "change_depth": 5 if booster is not None else None,
            "change_rate": 0.065 if booster is not None else None,
            "change_iterations": _rounds(self.model),
        }


def _rounds(model: Changes) -> int:
    return 0 if model.booster is None else int(model.booster.tree_count_)


def _direct(hist: History, rows: Any, cutoff: Any, seed: int, threads: int) -> Any:
    """The plain dated model on the same rows, as one of the alternatives."""
    from panelary.pyra._boost._model import PyraBoost

    return PyraBoost(
        task="regression",
        combination="none",
        stabilize="none",
        seed=seed,
        threads=threads,
    ).fit(
        rows,
        features=hist.features,
        entity=hist.entity,
        time=hist.time,
        target=hist.target,
        known_at=hist.known,
        available_at=hist.available,
        as_of=cutoff,
    )


def simplex_three(gram: np.ndarray, prior: np.ndarray, strength: float) -> np.ndarray:
    """Minimum of a penalized quadratic on a triangle, including all edges."""
    h = gram + strength * np.eye(3)
    b = strength * prior
    ones = np.ones(3)
    point, shift = np.linalg.solve(h, np.column_stack([b, ones])).T
    w: np.ndarray = point + (1.0 - point.sum()) / shift.sum() * shift
    if w.min() >= 0:
        return w
    # The unconstrained optimum is outside the triangle. On each edge only one
    # scalar remains. Endpoints are included by clipping.
    j = np.arange(3)
    i = np.roll(j, 1)
    fraction = (b[i] - b[j] + h[j, j] - h[i, j]) / (h[i, i] + h[j, j] - 2 * h[i, j])
    mat = np.zeros_like(h)
    mat[j, i] = np.clip(fraction, 0, 1)
    mat[j, j] = 1 - mat[j, i]
    cost = np.sum((mat @ h) * mat, axis=1) - 2 * mat @ b
    best: np.ndarray = mat[cost.argmin()]
    return best


def confirmed_lag(hist: History, rows: Any, x: Any) -> bool:
    """Whether the features hold two measured levels, the current and an earlier."""
    level = observation(x, hist.features)
    if level is None:
        return False
    previous = lags(hist, rows)[:, 0]
    valid = np.isfinite(previous)
    if valid.sum() < 24 or np.ptp(previous[valid]) == 0:
        return False
    return any(
        np.mean(numbers(x[key])[valid] == previous[valid]) >= 0.95
        for key in hist.features
        if key != level
    )


class Validated(Combined):
    """``combination="validated"``: the last value, the plain model and the changes."""

    shares: np.ndarray
    level_model: Any

    @classmethod
    def learn(
        cls, hist: History, rows: Any, x: Any, y: np.ndarray, seed: int, threads: int
    ) -> Validated | None:
        if (
            len(rows) < 48
            or len(hist.features) > 32
            or not confirmed_lag(hist, rows, x)
        ):
            return None
        split = _replay(hist, rows, x)
        if split is None:
            return None
        start, fit, val, level = split
        subset = rows.loc[fit]
        change = Changes(seed, threads).fit(
            hist, subset, x.loc[fit], y[fit], hist.features, level
        )
        baseline = _direct(hist, subset, start, seed, threads)
        # Both predictors were fitted using the same release cutoff. Each later
        # decision receives its own inputs, including intervening reports.
        forecasts = change.predict(hist, rows.loc[val], x.loc[val])
        direct = baseline._score(x.loc[val])
        clock = rows.loc[val, hist.time]
        weights = combination(forecasts, y[val], rows.loc[val, hist.entity], clock)
        last = forecasts[:, 0]
        moved = last + (forecasts - last[:, None]) @ weights
        errors = np.column_stack([last, direct, moved]) - y[val][:, None]
        dates = len(pd.unique(clock))
        # A single pooled risk matrix matches the scale of a loss taken across all
        # series. Penalize the distance from an equal split of the learned two.
        risk = covariance(errors, np.zeros(len(last)))
        strength = 0.75 * (0.5 + 1 / np.sqrt(dates))
        shares = simplex_three(risk, np.array([0.0, 0.5, 0.5]), strength)
        self = cls.__new__(cls)
        self.dates = dates
        self.checks = len(last)
        self.mix = weights
        self.shares = shares
        self.model = Changes(seed, threads).fit(hist, rows, x, y, hist.features, level)
        self.level_model = None
        if shares[1] > 0:
            self.level_model = _direct(hist, rows, hist.as_of, seed, threads)
        self.probe_rounds = baseline.info_["iterations"] + 64 + _rounds(change)
        self.weight = float(1 - shares[0] - shares[2] * self.mix[0])
        self.weights = {}
        return self

    def predict(self, hist: History, rows: Any, x: Any) -> np.ndarray:
        sources = self.model.predict(hist, rows, x)
        last = sources[:, 0]
        move = np.einsum("ij,j->i", sources - last[:, None], self.mix)
        value: np.ndarray = last + self.shares[2] * move
        if self.level_model is not None:
            value += self.shares[1] * (self.level_model._score(x) - last)
        return value

    def details(self) -> dict[str, Any]:
        result = super().details()
        count = 0 if self.level_model is None else self.level_model.info_["iterations"]
        names = ("last", "level", "changes")
        result.update(
            validation_weights=dict(zip(names, self.shares.tolist(), strict=True)),
            level_iterations=count,
            iterations=result["iterations"] + count,
            effective_combination="validated",
            schedule="validated panel",
        )
        if count and "CatBoost" not in result["backend"]:
            result["backend"] += " + CatBoost CPU"
        return result
