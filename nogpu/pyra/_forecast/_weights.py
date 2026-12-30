"""How the members are averaged.

Every member forecasts two or three practice windows it has not seen. From those
errors come

1. one set of starting weights shared by the whole panel: the non-negative
   weights, summing to one, with the least absolute error over all series. They
   may change along the horizon, through three knots;
2. a correction per series: a member that did well on this series counts for more,
   by a power of its relative error. The power is the one that works best when
   the correction is learned on one window and scored on another.

Errors count half as a share of the series' own scale and half as a share of its
level, each relative to the last-value forecast, as in the M4 competition's score.
"""

from __future__ import annotations

import warnings

import numpy as np

KNOTS = 3
POWERS = (0.5, 1.0, 1.5, 2.0, 3.0)
ROUNDS = 400


def error_scale(x: np.ndarray, m: int) -> float:
    """The mean absolute seasonal step of a history, kept above zero."""
    p = m if len(x) > m + 1 else 1
    scale = float(np.abs(x[p:] - x[:-p]).mean())
    if not np.isfinite(scale) or scale <= 0:
        scale = max(float(np.abs(x).mean()) * 1e-3, 1e-8)
    return scale


def _mean_error(D: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without a window
        e = np.nanmean(np.abs(D), 2)
    return np.where(np.isfinite(e), e, 1.0)


def _relative(D: np.ndarray) -> np.ndarray:
    """Each member's error over the mean member's. NaN when all are perfect."""
    e = _mean_error(D)
    mean = e.mean(1, keepdims=True)
    nan = np.full_like(e, np.nan)
    return np.asarray(np.divide(e, mean, out=nan, where=mean != 0) + 1e-9)


def _tilt(prior: np.ndarray, e: np.ndarray, power: float) -> np.ndarray:
    w = prior.T[None, :, :] * (e**-power)[:, :, None]
    return np.asarray(w / w.sum(1, keepdims=True))


def _hats(h: int) -> np.ndarray:
    """(steps, knots) weights of a straight-line interpolation between knots."""
    knots = min(KNOTS, h)
    if knots == 1:
        return np.ones((h, 1))
    at = np.linspace(0.0, h - 1.0, knots)
    gap = np.abs(np.arange(h)[:, None] - at[None, :]) / (at[1] - at[0])
    A = np.maximum(0.0, 1.0 - gap)
    return np.asarray(A / A.sum(1, keepdims=True))


def shared_weights(D: np.ndarray, h: int) -> np.ndarray:
    """The panel's starting weights, (steps, members).

    ``D`` holds scaled errors, (series, members, windows * steps). Solved by
    exponentiated gradient steps, averaged over the rounds.
    """
    rows, members, width = D.shape
    A = _hats(h)
    split = D.reshape(rows, members, width // h, h)
    cube: np.ndarray = split.transpose(3, 2, 0, 1).reshape(h, -1, members)
    ok = np.isfinite(cube).all(2)
    count = int(ok.sum())
    W = np.full((A.shape[1], members), 1.0 / members)
    if count == 0:
        return A @ W
    cube = np.ascontiguousarray(np.where(ok[:, :, None], cube, 0.0))
    steep = (A.T @ np.abs(cube).sum(1)).max(1) / count + 1e-12
    pace = np.sqrt(2 * np.log(members) / (np.arange(ROUNDS) + 1.0))
    rate = (-(1.0 / steep[:, None]) / count)[None] * pace[:, None, None]
    At = np.ascontiguousarray(A.T)
    total = np.zeros_like(W)
    for t in range(ROUNDS):
        sign = np.sign(np.matmul(cube, (A @ W)[:, :, None]))
        slope = np.matmul(sign.transpose(0, 2, 1), cube)[:, 0, :]
        W = W * np.exp(rate[t] * (At @ slope))
        W /= W.sum(1, keepdims=True)
        total += W
    return A @ (total / ROUNDS)


def _best_power(D: np.ndarray, prior: np.ndarray, h: int) -> float:
    """The power that does best when learned on one window and scored on the other."""
    a, b = D[:, :, :h], D[:, :, h : 2 * h]
    ok = np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    if ok.sum() < 2:
        return 1.0
    a, b = a[ok], b[ok]
    ea, eb = _relative(a), _relative(b)
    best, least = 1.0, np.inf
    for power in POWERS:
        loss = float(
            np.abs(np.einsum("nkh,nkh->nh", _tilt(prior, eb, power), a)).mean()
            + np.abs(np.einsum("nkh,nkh->nh", _tilt(prior, ea, power), b)).mean()
        )
        if loss < least - 1e-12:
            best, least = power, loss
    return best


def _weights(own: np.ndarray, has: np.ndarray, pool: np.ndarray, h: int) -> np.ndarray:
    prior = shared_weights(pool, h)
    w = _tilt(prior, _relative(own), _best_power(pool, prior, h))
    w[~has] = prior.T
    return w


def _in_order(D: np.ndarray) -> np.ndarray:
    """Rows in an order set by their contents, so sums do not depend on the panel's."""
    flat = np.nan_to_num(D.reshape(len(D), -1), nan=1e300)
    order = np.argsort(flat[:, 0], kind="stable")
    first = flat[order, 0]
    if (first[1:] == first[:-1]).any():  # ties: every column has a say
        order = np.lexsort(flat.T[::-1])
    return D[order]


def fit_weights(
    F: np.ndarray,
    truth: np.ndarray,
    scale: np.ndarray,
    has: np.ndarray,
    ends: np.ndarray | None,
) -> np.ndarray:
    """Weights (series, members, steps) from the practice windows 1, 2, ...

    ``F`` (windows + 1, series, members, steps) and ``truth`` are indexed by window,
    0 being the real forecast; ``scale`` and ``has`` (windows + 1, series) give each
    window's error scale and whether it exists. With ``ends``, a series learns only
    from series whose last row is no later than its own.
    """
    windows, rows, members, h = F.shape
    by_scale: list[np.ndarray] = []
    by_level: list[np.ndarray] = []
    naive_scale, naive_level = np.ones((2, windows, rows))
    for j in range(1, windows):
        f = np.where(has[j][:, None, None], F[j], 0.0)
        err = f - truth[j][:, None, :]
        level = np.maximum(np.abs(truth[j]).mean(1), 1e-12)
        for errors, by in ((by_scale, scale[j]), (by_level, level)):
            e = err / by[:, None, None]
            e[~has[j]] = np.nan
            errors.append(e)
        miss = np.abs(f[:, 0] - truth[j])
        size = np.abs(truth[j]) + np.abs(f[:, 0])
        naive_scale[j] = miss.mean(1) / scale[j]
        naive_level[j] = (200 * miss / np.maximum(size, 1e-12)).mean(1)

    def score(u: np.ndarray, v: np.ndarray, a: float, b: float) -> np.ndarray:
        return 0.5 * u / max(a, 1e-12) + 50.0 * v / max(b, 1e-12)

    if ends is None:
        parts = []
        for j in range(1, windows):
            u, v, ok = by_scale[j - 1], by_level[j - 1], has[j]
            if ok.any():
                a, b = (
                    float(naive_scale[j][ok].mean()),
                    float(naive_level[j][ok].mean()),
                )
                u = score(u, v, a, b)
            parts.append(u)
        D = np.concatenate(parts, 2)
        return _weights(D, has[1], D[has[1]], h)

    U, V = np.concatenate(by_scale, 2), np.concatenate(by_level, 2)
    out = np.empty((rows, members, h))
    for day in np.unique(ends):
        own = np.flatnonzero(ends == day)
        pool = has[1] & (ends <= day)
        if pool.any():
            a = float(np.mean(np.sort(naive_scale[1][pool])))
            b = float(np.mean(np.sort(naive_level[1][pool])))
            D = _in_order(score(U[pool], V[pool], a, b))
            out[own] = _weights(score(U[own], V[own], a, b), has[1][own], D, h)
        else:
            # Nobody has a practice window by then: every row is unscored.
            out[own] = 1.0 / members
    return out


def mix(w: np.ndarray, F: np.ndarray) -> np.ndarray:
    return np.asarray(np.einsum("nkh,nkh->nh", w, np.nan_to_num(F)))
