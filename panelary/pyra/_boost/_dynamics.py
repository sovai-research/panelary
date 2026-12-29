"""One-step changes in each entity's own units, with two small tree ensembles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from panelary.pyra._boost._history import History, pooled_weights
from panelary.pyra._boost._input import numbers
from panelary.pyra._boost._lazy import pd

# Positions count backwards from a decision in the ledger of released labels.
LAGS = np.array([2, 3, 4, 5, 7, 8, 12, 13, 24, 25, 48, 49])


def quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """31 training cuts per column, and the bin of every value."""
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Binning requires a nonempty finite matrix")
    ranks = (len(x) - 1) * np.arange(1, 32) // 32
    cuts = np.sort(x.T, axis=1)[:, ranks]
    bins = np.empty((x.shape[1], len(x)), dtype=np.uint8)
    for j, edges in enumerate(cuts):
        bins[j] = np.searchsorted(edges, x[:, j])
    return cuts, bins


def _boost(
    bins: np.ndarray, target: np.ndarray, rounds: int, step: float, penalty: float
) -> tuple[np.ndarray, np.ndarray]:
    residual = np.array(target, dtype=float, copy=True)
    rules = np.empty((rounds, 2, 2), dtype=np.int32)
    values = np.empty((rounds, 4))
    for tree, leaves in zip(rules, values, strict=True):
        ids = np.zeros(len(target), dtype=np.intp)
        for level in range(2):
            best = np.float64(-1.0)
            for col, b in enumerate(bins):
                code = ids * 32 + b
                size = 32 << level
                nums = np.bincount(code, minlength=size).reshape(-1, 32).cumsum(axis=1)
                sums = (
                    np.bincount(code, weights=residual, minlength=size)
                    .reshape(-1, 32)
                    .cumsum(axis=1)
                )
                right = sums[:, -1:] - sums
                score = (
                    sums * sums / (nums + penalty)
                    + right * right / (nums[:, -1:] - nums + penalty)
                ).sum(axis=0)
                # Keep the first of tied cuts. Reversing two children can change the
                # order of summation and the last bits of the split gain.
                peak = score[:-1].max()
                if peak > best * (1.0 + 1e-12):
                    best = peak
                    tree[level] = col, (score[:-1] >= peak * (1.0 - 1e-12)).argmax()
            column, cut = tree[level]
            ids = 2 * ids + (bins[column] > cut)
        counts = np.bincount(ids, minlength=4)
        total = np.bincount(ids, weights=residual, minlength=4)
        leaves[:] = step * total / (counts + penalty)
        residual -= leaves[ids]
    return rules, values


@dataclass
class Trees:
    """Two-level regression trees that split a whole level on one rule."""

    features: np.ndarray
    thresholds: np.ndarray
    values: np.ndarray

    @classmethod
    def fit(
        cls,
        design: tuple[np.ndarray, np.ndarray],
        target: np.ndarray,
        rounds: int,
        step: float,
        penalty: float,
    ) -> Trees:
        """Boost on the output of :func:`quantize`, which several fits can share."""
        cuts, bins = design
        if target.shape != (bins.shape[1],) or not np.isfinite(target).all():
            raise ValueError("Invalid training residuals")
        rules, values = _boost(bins, target, rounds, step, penalty)
        features = rules[:, :, 0]
        return cls(features, cuts[features, rules[:, :, 1]], values)

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(len(x))
        trees = np.arange(len(self.values))
        for start in range(0, len(x), 4096):
            chunk = x[start : start + 4096]
            idx = chunk[:, self.features] > self.thresholds
            # Keep each row's trees adjacent. Otherwise advanced indexing can
            # produce a different reduction order for a singleton.
            leaf = idx[:, :, 0].astype(np.uint8, order="C")
            leaf <<= 1
            leaf |= idx[:, :, 1]
            scores = np.ascontiguousarray(self.values[trees, leaf])
            out[start : start + len(chunk)] = scores.sum(axis=1)
        return out


def observation(x: Any, covariates: Sequence[Any]) -> Any:
    """The feature that agrees with the last released outcome, or None."""
    valid = x["__pyra_support"].to_numpy() > 0
    if valid.sum() < 24 or valid.mean() < 0.5:
        return None
    last = x["__pyra_last"].to_numpy(float)[valid]
    if not np.isfinite(last).all() or len(np.unique(last)) < 3:
        return None
    matches = []
    for key in covariates:
        values = numbers(x[key])
        if np.isfinite(values).all():
            matches.append((np.mean(values[valid] == last), key))
    if matches:
        rate, name = max(matches, key=lambda pair: pair[0])
        if rate >= 0.9:
            return name
    return None


def lags(history: History, rows: Any) -> np.ndarray:
    """Earlier outcomes, already released at each row's own decision."""
    out = np.full((len(rows), len(LAGS)), np.nan)
    time = history.dates(rows)[history.time].to_numpy()
    groups = rows.groupby(history.entity, observed=True, sort=False).indices
    for key, idx in groups.items():
        if key not in history.events:
            continue
        release, _, v = history.events[key]
        p = np.searchsorted(release, time[idx], side="right")[:, None] - LAGS
        out[idx] = np.where(p >= 0, v[np.maximum(p, 0)], np.nan)
    return out


def _solve(z: np.ndarray, y: np.ndarray, strength: float) -> np.ndarray:
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += strength
    return np.linalg.solve(gram, z.T @ y)


class Dynamics:
    """A shared ridge model of changes, entity deviations, then shallow trees.

    ``predict`` returns seven forecasts per row: the last value, the shared model,
    the model with entity deviations, that model with a tree correction, trees
    alone, the same season as before, and the last change repeated.
    """

    names: tuple[str, ...] = (
        "last",
        "global",
        "local",
        "residual",
        "trees",
        "season",
        "drift",
    )

    def fit(
        self,
        hist: History,
        rows: Any,
        x: Any,
        y: np.ndarray,
        features: Sequence[Any],
        level: Any,
    ) -> Dynamics:
        self.level = level
        self.features = [k for k in features if k != level]
        g, groups = pd.factorize(rows[hist.entity])
        self.groups = groups
        a = x[level].to_numpy(float)
        delta = y - a
        count = np.bincount(g)
        energy = np.bincount(g, weights=delta**2)
        size = np.bincount(g, weights=a**2)
        tiny = np.sqrt(np.finfo(float).tiny)
        self.scale = np.maximum(np.sqrt((energy + 1e-12 * size) / count), tiny)
        self.fallback = float(np.median(self.scale))
        v = numbers(x[self.features])
        hz = lags(hist, rows)
        # Identify supplied lag measurements by an exact match to the ledger.
        self.season: int | None = None
        self.is_level = np.zeros(v.shape[1], bool)
        quality = 0
        for j, col in enumerate(v.T):
            if not np.isfinite(col).any():
                continue
            zz = np.isfinite(col)[:, None] & np.isfinite(hz)
            hits = (zz & (col[:, None] == hz)).sum(axis=0)
            length = zz.sum(axis=0)
            rate = hits / np.maximum(length, 1)
            good = (rate >= 0.95) & (length >= max(12, len(col) // 10))
            if good.any():
                self.is_level[j] = True
                # The shortest matching period is the fundamental cycle.
                lag = LAGS[good][0]
                if lag > 2 and lag > quality:
                    self.season = j
                    quality = lag
            else:
                ok = np.isfinite(col)
                distance = np.linalg.norm((col - a)[ok])
                self.is_level[j] = distance < 0.65 * np.linalg.norm(a[ok])
        # Scale other quantities in training units, avoiding count or currency units.
        self.center = np.zeros(v.shape[1])
        self.width = np.ones(v.shape[1])
        for j, col in enumerate(v.T):
            vals = col[np.isfinite(col)]
            if len(vals):
                self.center[j] = np.mean(vals)
                self.width[j] = np.std(vals) or 1.0
        z, _ = self.design(a, v, hz, self.scale[g])
        target = delta / self.scale[g]
        # Fit one pooled slope then shrink each series' deviations toward it.
        self.beta = _solve(z, target, max(4.0, len(z) * 0.006))
        errors = target - z @ self.beta
        self.local = np.zeros((len(groups) + 1, len(self.beta)))
        members = np.split(np.argsort(g, kind="stable"), count.cumsum()[:-1])
        for code, idx in enumerate(members):
            self.local[code] = _solve(z[idx], errors[idx], 32.0)
        blended = errors - np.einsum("ij,ij->i", z, self.local[g])
        self._learn(z, target, blended)
        return self

    def _learn(self, z: np.ndarray, target: np.ndarray, blended: np.ndarray) -> None:
        penalty = max(5.0, len(z) * 0.001)
        design = quantize(z)
        self.correction = Trees.fit(design, blended, 24, 0.18, penalty)
        self.direct = Trees.fit(design, target, 40, 0.18, penalty)

    def design(
        self, a: np.ndarray, v: np.ndarray, hz: np.ndarray, unit: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        lag = (hz - a[:, None]) / unit[:, None]
        observed = np.isfinite(lag)
        lag = np.where(observed, lag, 0.0)
        drift = -lag[:, 0]
        season: np.ndarray = np.zeros(len(a))
        if self.season is not None:
            raw = (v[:, self.season] - a) / unit
            season = np.where(np.isfinite(raw), raw, 0.0)
        b = (v - self.center) / self.width
        b[:, self.is_level] = (v[:, self.is_level] - a[:, None]) / unit[:, None]
        b = np.where(np.isfinite(b), b, 0.0)
        # Short and long signed changes plus a damped estimate of local drift.
        short = lag[:, :3].sum(axis=1) / np.maximum(1, observed[:, :3].sum(axis=1))
        long = lag.sum(axis=1) / np.maximum(1, observed.sum(axis=1))
        z = np.column_stack([np.ones(len(a)), b, lag, short, long, np.abs(drift)])
        return np.clip(z, -8, 8), np.column_stack([season, drift])

    def predict(self, hist: History, rows: Any, x: Any) -> np.ndarray:
        g = self.groups.get_indexer(rows[hist.entity])
        raw = numbers(x[self.level])
        a = np.where(np.isfinite(raw), raw, x["__pyra_last"].to_numpy(float))
        if not np.isfinite(a).all():
            raise ValueError("A current or released measurement is required")
        cold = np.maximum(self.fallback, 0.1 * np.abs(a))
        units = np.where(g >= 0, self.scale[g], cold)
        v = numbers(x[self.features])
        hz = lags(hist, rows)
        z, extra = self.design(a, v, hz, units)
        choices = self._changes(z, g, extra, hz, a, units)
        out: np.ndarray = a[:, None] + units[:, None] * np.clip(choices, -8, 8)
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
        # A matrix product can sum a final partial block in a different order from
        # earlier rows. Use the same contiguous reduction for every row.
        z = np.ascontiguousarray(z)
        shared = np.sum(z * self.beta, axis=1)
        local = shared + np.sum(z * self.local[g], axis=1)
        residual = local + self.correction.predict(z)
        tree = self.direct.predict(z)
        return np.column_stack([np.zeros(len(a)), shared, local, residual, tree, extra])


@dataclass
class Bank:
    """A model refitted on all rows, with forecasts an earlier fit made for replay."""

    model: Any
    forecasts: np.ndarray
    response: np.ndarray
    ids: Any
    times: Any


def bank(
    hist: History,
    rows: Any,
    x: Any,
    y: np.ndarray,
    features: Sequence[Any],
    factory: Callable[[], Dynamics] = Dynamics,
) -> Bank | None:
    """Replay later dates with a model fitted before them, then fit on everything."""
    dates = rows[hist.time].unique()
    if len(dates) < 8 or len(rows) < 48 or len(features) > 32 or not features:
        return None
    start = dates[-min(60, max(3, len(dates) // 3))]
    fit = (rows[hist.time] < start) & (rows[hist.known] <= start)
    val = rows[hist.time] >= start
    if fit.sum() < 32 or val.sum() < 12:
        return None
    level = observation(x.loc[fit], features)
    if level is None:
        return None
    probe = factory().fit(hist, rows.loc[fit], x.loc[fit], y[fit], features, level)
    forecasts = probe.predict(hist, rows.loc[val], x.loc[val])
    full = factory().fit(hist, rows, x, y, features, level)
    later = rows.loc[val]
    return Bank(full, forecasts, y[val], later[hist.entity], later[hist.time])


class Adaptive:
    """The mean of the four learned forecasts, with a share kept per entity."""

    def __init__(self, result: Bank) -> None:
        self.model = result.model
        validation = result.forecasts
        change = validation[:, 1:5].mean(axis=1) - validation[:, 0]
        truth = result.response - validation[:, 0]
        self.weight, self.dates, self.weights = pooled_weights(
            change, truth, result.times, result.ids
        )

    def details(self) -> dict[str, Any]:
        return {}

    def predict(self, hist: History, rows: Any, x: Any) -> np.ndarray:
        p = self.model.predict(hist, rows, x)
        kept = rows[hist.entity].astype(object).map(self.weights)
        weight = kept.fillna(self.weight).to_numpy(float)
        out: np.ndarray = p[:, 0] + weight * (p[:, 1:5].mean(axis=1) - p[:, 0])
        return out
