"""Guards on the forecast, and the range around it.

The range is learned from the practice windows (split conformal prediction). Each
practice error is divided by the scale its series had *before* that window, so
that a calm and a wild series can share one pool. From the pool come the growth of
the error along the horizon, the shape of its distribution, its tails beyond the
last pooled values (a generalised Pareto fit, Hosking and Wallis, 1987) and how
errors at different steps move together (shrunk as in Schäfer and Strimmer, 2005).
A series gets that shape times its own scale. Its scale is its usual step size,
widened when the members disagree.

Positive series are handled in logs, so their ranges are ratios. A series with a
value at or below zero gets additive ranges.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from nogpu._internal._deps import have, require
from nogpu.pyra._forecast._weights import mix

LEVELS = np.arange(1, 100) / 100.0
OWN = 3.0  # practice windows at which a series' own scale weighs as much as the pool


class _Normal:
    """Normal probabilities and quantiles on arrays of finite values."""

    ndtr = np.vectorize(NormalDist().cdf, otypes=[float])
    ndtri = np.vectorize(NormalDist().inv_cdf, otypes=[float])


def _special() -> Any:
    if not have("scipy"):
        return _Normal
    return require("scipy.special", extra="pyra", feature="PyraForecast")


# Guards ------------------------------------------------------------------------


def _positive(
    f: np.ndarray, members: np.ndarray, top: np.ndarray, low: np.ndarray
) -> np.ndarray:
    """Replace a broken row by the median member and cap positive series."""
    bad = ~np.isfinite(f).all(1) | ((f <= 0).any(1) & (low != 0))
    if bad.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f = np.where(bad[:, None], np.nanmedian(members, 1), f)
    return np.where((low >= 0)[:, None], np.clip(f, 0.0, 3.0 * top[:, None]), f)


def guard(
    f: np.ndarray, members: np.ndarray, seen: dict, tail: np.ndarray, m: int
) -> np.ndarray:
    """Keep every forecast within reach of its own history.

    A forecast that strays from the last cycle plus the mean drift by more than
    the range of the history gives way, step by step, to the median of itself, the
    last value and the last cycle.
    """
    top, low = seen["max"], seen["min"]
    f = _positive(_positive(f, members, top, low), members, top, low)
    h, width = f.shape[1], tail.shape[1]
    lag = np.where(seen["n"] >= m, m, 1)
    k = width - lag[:, None] + np.arange(h)[None, :] % lag[:, None]
    again = np.take_along_axis(tail, k, 1)
    last = np.repeat(seen["last"][:, None], h, 1)
    step = (seen["last"] - seen["first"]) / np.maximum(seen["n"] - 1, 1)
    centre = again + step[:, None] * np.arange(1, h + 1)
    reach = np.maximum(top - low, 1e-12 * np.maximum(np.abs(top), 1.0))
    finite = np.isfinite(f)
    far = ~finite.all(1) | (np.abs(f - centre).max(1) > reach)
    if far.any():
        safe = np.median(np.stack([np.where(finite, f, last), last, again]), 0)
        f = np.where(far[:, None], safe, f)
    return np.where((low >= 0)[:, None], np.clip(f, 0.0, 3.0 * top[:, None]), f)


# Scales ------------------------------------------------------------------------


def _step_size(x: np.ndarray, m: int) -> float:
    """The mean absolute seasonal step, or the plain one, kept above zero."""
    for lag in (m, 1):
        if len(x) > lag:
            s = float(np.mean(np.abs(x[lag:] - x[:-lag])))
            if np.isfinite(s) and s > 0:
                return s
    return max(abs(float(np.mean(x))), 1.0) * 1e-3


def _log_step_size(x: np.ndarray, m: int) -> float:
    """The step size in logs, blended with that of the steps around their median."""
    z = np.log(x)
    s = _step_size(z, m)
    p = m if len(z) > m + 1 else 1
    d = z[p:] - z[:-p]
    if len(d) >= 2:
        around = max(float(np.mean(np.abs(d - np.median(d)))), 0.05 * s)
        s = s**0.5 * around**0.5
    return s


def _still(x: np.ndarray) -> int:
    """How many values a history starts with before the first one that differs."""
    other = np.flatnonzero(x != x[0])
    return int(other[0]) if len(other) else len(x)


def _disagreement(F: np.ndarray, additive: bool) -> np.ndarray:
    """The median distance of the members from their median, (series, steps)."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        v = (
            np.where(np.isfinite(F), F, np.nan)
            if additive
            else np.log(np.where(np.isfinite(F) & (F > 0), F, np.nan))
        )
        out = np.nanmedian(np.abs(v - np.nanmedian(v, 1)[:, None, :]), 1)
    return np.where(np.isfinite(out), out, 0.0)


def _widen(F: np.ndarray, s: np.ndarray, additive: bool) -> np.ndarray:
    spread = _disagreement(F, additive) / s[:, None]
    return np.asarray(s[:, None] * (1.0 + np.minimum(spread, 10)) ** 0.5)


# The pool ------------------------------------------------------------------------


def _sum(v: np.ndarray) -> float:
    """A sum that does not depend on the order of the values."""
    return float(np.sum(np.sort(v[np.isfinite(v)])))


def _spread_out(v: np.ndarray) -> np.ndarray:
    """Empirical quantiles of sorted errors, widened for a small sample."""
    level = np.clip(0.5 + (LEVELS - 0.5) * (len(v) + 1) / len(v), 0.0, 1.0)
    return np.asarray(np.quantile(v, level))


def _pareto(x: np.ndarray) -> tuple[float, float]:
    """Generalised Pareto shape and scale by probability-weighted moments."""
    x = np.sort(x[np.isfinite(x) & (x > 0)])
    n = len(x)
    if n < 10:
        return 0.0, float(np.mean(x)) if n else 1.0
    a0 = float(np.mean(x))
    a1 = float(np.mean(x * (n - 1 - np.arange(n)) / (n - 1)))
    den = a0 - 2.0 * a1
    if den <= 1e-12:
        return -0.5, a0
    return float(np.clip(a0 / den - 2.0, -0.5, 0.5)), max(2.0 * a0 * a1 / den, 1e-9)


def _beyond(fit: tuple[float, float], p: np.ndarray) -> np.ndarray:
    k, scale = fit
    return np.asarray(-scale * np.log(p) if abs(k) < 1e-6 else scale / k * (1.0 - p**k))


def _tails(Z: np.ndarray, pooled: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Replace the outer percentiles by the Pareto fit, joined at each step."""
    if len(pooled) < 50:
        return Z
    typical = float(np.median(count))
    cut = min(1.0 / np.sqrt(typical), 0.1) if typical > 0 else 0.1
    v = pooled - float(np.quantile(pooled, 0.5))
    high, low = float(np.quantile(v, 1.0 - cut)), float(np.quantile(v, cut))
    up = np.flatnonzero(LEVELS - (1.0 - cut) > 1e-12)
    down = np.flatnonzero(cut - LEVELS > 1e-12)
    above, below = _pareto(v[v > high] - high), _pareto(low - v[v < low])
    top = np.array([np.interp(1.0 - cut, LEVELS, z) for z in Z.T])
    end = np.array([np.interp(cut, LEVELS, z) for z in Z.T])
    out = Z.copy()
    out[up] = top[None, :] + _beyond(above, (1.0 - LEVELS[up]) / cut)[:, None]
    out[down] = end[None, :] - _beyond(below, LEVELS[down] / cut)[:, None]
    return out


def _ranks(v: np.ndarray) -> np.ndarray:
    """One-based ranks of a finite vector, with tied values at the midpoint."""
    if have("scipy"):
        stats = require("scipy.stats", extra="pyra", feature="PyraForecast")
        return np.asarray(stats.rankdata(v, method="average"))
    _, group, counts = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[group]


def _links(V: np.ndarray) -> np.ndarray:
    """The correlation of the errors between steps, shrunk to an AR(1) pattern."""
    ndtri = _special().ndtri
    h = V.shape[1]
    W = np.full_like(V, np.nan)
    for j in range(h):
        ok = np.isfinite(V[:, j])
        if ok.sum() >= 10:
            W[ok, j] = ndtri(_ranks(V[ok, j]) / (ok.sum() + 1.0))
    a, b = W[:, :-1], W[:, 1:]
    both = np.isfinite(a) & np.isfinite(b)
    ab, aa, bb = (_sum(np.where(both, v, np.nan)) for v in (a * b, a * a, b * b))
    rho = float(np.clip(ab / np.sqrt(aa * bb), -0.99, 0.999)) if aa * bb > 0 else 0.0
    lag = np.abs(np.arange(h)[:, None] - np.arange(h)[None, :])
    target = np.where(lag == 0, 1.0, np.sign(rho) * np.abs(rho) ** lag)
    full = W[np.isfinite(W).all(1)]
    n = len(full)
    if n < 10 or h == 1:
        return target
    full = full[np.lexsort(full.T[::-1])]
    cross = full.T @ full
    sd = np.sqrt(np.maximum(np.diag(cross), 1e-12))
    raw = cross / sd[:, None] / sd[None, :]
    z = (full - full.mean(0)) / np.maximum(full.std(0, ddof=1), 1e-12)
    mean = (z.T @ z) / n
    square = (z**2).T @ (z**2) - n * mean**2
    var = n / (n - 1.0) ** 3 * np.maximum(square, 0.0)
    off = lag > 0
    gap = float(np.sum((mean * n / (n - 1.0) - target)[off] ** 2))
    lam = float(np.clip(np.sum(var[off]) / gap, 0.0, 1.0)) if gap > 0 else 1.0
    return np.asarray((1.0 - lam) * raw + lam * target)


@dataclass
class Ranges:
    """Frozen widths. ``pool`` says which shape and which links a series uses."""

    scale: np.ndarray  # (series, steps)
    additive: np.ndarray  # (series,)
    floor: np.ndarray  # (series,): the range may not go below zero
    errors: np.ndarray  # (series,): practice windows of its own
    pool: np.ndarray  # (series,)
    shapes: list[np.ndarray]  # (percentiles, steps) each
    links: list[np.ndarray]  # (steps, steps) each

    def at(self, f: np.ndarray, which: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Percentiles ``which`` around the forecast, (series, percentiles, steps)."""
        shape = np.stack([s[which] for s in self.shapes])[self.pool]
        band = np.sort(self.scale[:, None, :] * shape, axis=1)
        f = f[:, None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            ratio = (f > 0).all(2, keepdims=True)
            logs = np.where(ratio, f * np.exp(band), f * (1.0 + band))
            q = np.where(self.additive[:, None, None], f + band, logs)
        q = np.sort(q, axis=1)
        return np.where(self.floor[:, None, None], np.maximum(q, 0.0), q)

    def total(self, f: np.ndarray) -> np.ndarray:
        """Percentiles of the sum over all steps, (series, percentiles)."""
        q = self.at(f)
        s = np.maximum((q[:, 83] - q[:, 15]) / 2.0, 0.0)
        links = np.stack(self.links)[self.pool]
        var = np.maximum(np.einsum("nj,njk,nk->n", s, links, s), 0.0)
        whole = s.sum(1)
        ratio = np.where(whole > 0, np.sqrt(var) / np.where(whole > 0, whole, 1.0), 1.0)
        out = f.sum(1)[:, None] + ratio[:, None] * (q - f[:, None, :]).sum(2)
        out = np.sort(out, axis=1)
        return np.where(self.floor[:, None], np.maximum(out, 0.0), out)

    def paths(self, f: np.ndarray, count: int, seed: int) -> np.ndarray:
        """Joint draws, (series, count, steps), from a Gaussian copula."""
        q = self.at(f)
        rows, _, h = q.shape
        z = np.random.default_rng(seed).standard_normal((rows, count, h))
        for k, link in enumerate(self.links):
            val, vec = np.linalg.eigh(link)
            root = vec * np.sqrt(np.maximum(val, 0))[None, :]
            norm = np.linalg.norm(root, axis=1, keepdims=True)
            root = np.divide(root, norm, out=np.eye(h), where=norm > 0)
            z[self.pool == k] = z[self.pool == k] @ root.T
        at = np.clip(_special().ndtr(z) * 100.0 - 1.0, 0.0, 98.0)
        low = np.minimum(np.floor(at).astype(int), 97)
        part = at - low
        i, j = np.arange(rows)[:, None, None], np.arange(h)[None, None, :]
        return np.asarray(q[i, low, j] * (1.0 - part) + q[i, low + 1, j] * part)


def _pool(E: np.ndarray) -> tuple[np.ndarray, ...]:
    """Own scale, windows, growth, shape and links of the scaled errors.

    ``E`` is (series, windows, steps), NaN where a window is missing.
    """
    rows, windows, h = E.shape
    size = np.abs(E)
    count = np.isfinite(E).reshape(-1, h).sum(0)
    grow = np.array([_sum(size[:, :, j]) for j in range(h)]) / np.maximum(count, 1)
    root = np.sqrt(np.arange(1, h + 1, dtype=np.float64))
    ok = count >= 10
    if ok.any():
        grow = np.where(ok, grow, float(np.sum(grow[ok]) / np.sum(root[ok])) * root)
    else:
        grow = root
    grow = np.maximum.accumulate(np.maximum(grow, 1e-9))

    own = np.isfinite(E).any(2).sum(1)
    mean = np.ones(rows)
    has = own > 0
    if has.any():
        ratio = (size / grow[None, None, :])[has].reshape(int(has.sum()), -1)
        mean[has] = np.maximum(np.nanmean(ratio, axis=1), 1e-6)
    c = np.exp(own / (own + OWN) * np.log(mean))

    V = (E / (c[:, None, None] * grow[None, None, :])).reshape(-1, h)
    pooled = np.sort(V[np.isfinite(V)])
    Z = np.empty((len(LEVELS), h))
    for j in range(h):
        v = np.sort(V[np.isfinite(V[:, j]), j])
        if len(v) < 30:
            v = pooled
        # Too few errors anywhere: the range of a random walk with these steps.
        Z[:, j] = _spread_out(v) if len(v) >= 10 else _special().ndtri(LEVELS) / 0.8
    return c, own, grow, _tails(Z - Z[49], pooled, count), _links(V)


def _one_kind(
    X: list[np.ndarray],
    m: int,
    ends: np.ndarray | None,
    F: np.ndarray,
    truth: np.ndarray,
    has: np.ndarray,
    w: np.ndarray,
    additive: bool,
) -> Ranges:
    """Ranges for every series on one scale, additive or log."""
    windows, rows, _, h = F.shape

    def usable(x: np.ndarray) -> bool:
        return additive or bool(x.min() > 0)

    def step(x: np.ndarray) -> float:
        return _step_size(x, m) if additive else _log_step_size(x, m)

    def scaled(f: np.ndarray, sig: np.ndarray, j: int, ok: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            e = truth[j] - f if additive else np.log(truth[j] / f)
            good = ok[:, None] & np.isfinite(e)
            if not additive:
                good &= (truth[j] > 0) & (f > 0)
            return np.where(good, e, np.nan) / sig

    mixed = np.full((rows, windows - 1, h), np.nan)
    plain = np.full_like(mixed, np.nan)
    for j in range(1, windows):
        ok, s = has[j].copy(), np.ones(rows)
        for i in np.flatnonzero(ok):
            before = X[i][: -j * h]
            ok[i] = usable(before)
            if ok[i]:
                s[i] = step(before)
        sig = _widen(F[j], s, additive)
        mixed[:, j - 1] = scaled(mix(w, F[j]), sig, j, ok)
        if ends is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                plain[:, j - 1] = scaled(np.nanmean(F[j], 1), sig, j, ok)

    sig = _widen(F[0], np.array([step(x) if usable(x) else 1.0 for x in X]), additive)
    out = Ranges(
        scale=np.empty((rows, h)),
        additive=np.full(rows, additive),
        floor=np.zeros(rows, dtype=bool),
        errors=np.zeros(rows, dtype=int),
        pool=np.zeros(rows, dtype=int),
        shapes=[],
        links=[],
    )
    days = np.zeros(rows, dtype=int) if ends is None else ends
    back = np.arange(windows - 1) * h
    done = days[:, None] - back  # the last step of each window
    n = np.array([len(x) for x in X])
    still = np.array([_still(x) for x in X])
    flat = still[:, None] >= n[:, None] - back - h  # nothing moved before the window
    for k, day in enumerate(np.unique(days)):
        own = np.flatnonzero(days == day)
        # The weights of a series that ends later have seen later data, so its
        # earlier windows count with the plain mean of the members instead.
        E = np.where((days <= day)[:, None, None], mixed, plain)
        # A flat past gives no step size to measure a later move by, so once a
        # series has moved, the windows from before that are left out.
        moved = still < n - np.maximum(days - day, 0)
        E = np.where(((done <= day) & ~(flat & moved[:, None]))[:, :, None], E, np.nan)
        rows_in = np.union1d(np.flatnonzero(np.isfinite(E).any((1, 2))), own)
        at = np.searchsorted(rows_in, own)
        c, count, grow, shape, links = _pool(E[rows_in])
        out.scale[own] = sig[own] * c[at, None] * grow
        out.errors[own], out.pool[own] = count[at], k
        out.shapes.append(shape)
        out.links.append(links)
    return out


def fit_ranges(
    X: list[np.ndarray],
    m: int,
    ends: np.ndarray | None,
    F: np.ndarray,
    truth: np.ndarray,
    has: np.ndarray,
    w: np.ndarray,
) -> Ranges:
    """Ranges from the practice windows; arguments as in ``fit_weights``."""
    low = np.array([x.min() for x in X])
    out = _one_kind(X, m, ends, F, truth, has, w, False)
    add = low <= 0
    if add.any():
        other = _one_kind(X, m, ends, F, truth, has, w, True)
        for name in ("scale", "additive", "errors"):
            getattr(out, name)[add] = getattr(other, name)[add]
        out.pool[add] = other.pool[add] + len(out.shapes)
        out.shapes += other.shapes
        out.links += other.links
        out.floor = low == 0
    return out
