"""The member bank: small classic methods, each frozen after one fit.

On the model scale of :mod:`._front`, as levels and as logs (``_log``):

``naive``              the last value
``ses``                simple exponential smoothing
``theta``              half a straight line, half smoothing of the rest
                       (Assimakopoulos and Nikolopoulos, 2000)
``damped``             Holt's trend, damped
``drift``              the last value plus the mean step; ``shrunk_drift`` pulls a
                       weak step to zero, ``median_drift`` uses the median step
``ar1_drift``          the steps follow a first-order autoregression
``ridge_ar``           ridge regression of each horizon on the latest values

On the data's own scale, with their own seasonal treatment:

``seasonal_naive``     the last cycle again
``seasonal_level``     the mean of the last cycle times the mean shape of three
``shape_level``        a fixed recent shape times a damped trend, the idea of
                       FLAIR (Honda, 2026, arXiv:2605.07222)
``arima``              (0,1,1)(0,1,1) when the season shows, else (0,1,1) with drift
``holt_winters``       additive damped Holt-Winters, on logs and on the model scale

A trailing ``_found`` marks a seasonal member run on the cycle found in the data.

Parameters come from small grids by one-step squared error. ``fit`` functions
return ``(parameters, state)``, ``forecast`` functions read them, and ``step``
functions take one new value per series, for the rows where ``act`` is true, and
move the state alone.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nogpu._internal._deps import have, require

Pair = tuple[dict[str, Any], dict[str, Any]]


def _lfilter(a: float, x: np.ndarray) -> np.ndarray:
    """``y[t] = a * y[t - 1] + x[t]`` along axis 1."""
    if not have("scipy"):
        # Keep the same order of operations as the one-lag SciPy filter. This
        # matters when two grid points have nearly identical squared errors.
        y = np.array(x, dtype=np.float64, copy=True)
        for t in range(1, y.shape[1]):
            y[:, t] += a * y[:, t - 1]
        return y
    signal = require("scipy.signal", extra="pyra", feature="PyraForecast")
    out: np.ndarray = signal.lfilter([1.0], [1.0, -a], x, axis=1)
    return out


def _if(act: np.ndarray, new: np.ndarray, old: np.ndarray) -> np.ndarray:
    return np.where(act.reshape(act.shape + (1,) * (old.ndim - 1)), new, old)


def _by_length(n: np.ndarray, ratio: float = 1.5) -> list[np.ndarray]:
    """Rows in groups of similar length, the longest first within each group."""
    groups: list[list[int]] = []
    first = 0
    for i in np.lexsort((np.arange(len(n)), n)):
        if not groups or n[i] > ratio * first:
            groups.append([])
            first = n[i]
        groups[-1].append(int(i))
    return [np.array(g[::-1]) for g in groups]


def _left(xs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = np.array([len(x) for x in xs])
    Z = np.zeros((len(xs), int(n.max())))
    for i, x in enumerate(xs):
        Z[i, : len(x)] = x
    return Z, n


def _right(xs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.array([len(x) for x in xs])
    size = int(n.max())
    Z = np.zeros((len(xs), size))
    for i, x in enumerate(xs):
        Z[i, size - len(x) :] = x
    return Z, size - n, n


def _unit(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows divided by a power of two, so that squares cannot overflow.

    The recursions are linear in the data, and a power of two divides exactly,
    so the fit is the same to the last bit.
    """
    top = np.abs(Z).max(1)
    ok = np.isfinite(top) & (top > 0)
    scale = np.ones(len(Z))
    scale[ok] = np.ldexp(1.0, np.frexp(top[ok])[1])
    return Z / scale[:, None], scale


# Smoothing and damped trend --------------------------------------------------

ALPHAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])


def _trend_grid(
    alphas: list[float], ratios: list[float], damps: list[float]
) -> np.ndarray:
    a, r, p = (g.ravel() for g in np.meshgrid(alphas, ratios, damps, indexing="ij"))
    return np.stack([a, a * r, p])


TREND = _trend_grid([0.1, 0.3, 0.6], [0.02, 0.1, 0.3], [0.8, 0.9, 0.98])
SHAPE_TREND = _trend_grid(
    [0.1, 0.3, 0.5, 0.8, 1.0], [0.01, 0.05, 0.2], [0.8, 0.9, 0.98]
)


def _smooth(xs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Exponential smoothing: the last level and the best weight per series."""
    level, alpha = np.empty(len(xs)), np.empty(len(xs))
    a = ALPHAS[None, :]
    for c in _by_length(np.array([len(x) for x in xs])):
        Z, n = _left([xs[i] for i in c])
        Z, scale = _unit(Z)
        size = Z.shape[1]
        live = np.searchsorted(-n, -np.arange(size), side="left")
        lev = np.repeat(Z[:, :1], len(ALPHAS), 1)
        sse = np.zeros_like(lev)
        for t in range(1, size):
            k = live[t]
            e = Z[:k, t : t + 1] - lev[:k]
            sse[:k] += e * e
            lev[:k] += a * e
        j = np.argmin(sse, 1)
        level[c] = lev[np.arange(len(c)), j] * scale
        alpha[c] = ALPHAS[j]
    return level, alpha


def _damped(xs: list[np.ndarray], grid: np.ndarray, lead: int) -> dict[str, np.ndarray]:
    """Damped Holt: the last level and slope and the best weights per series."""
    out = {k: np.empty(len(xs)) for k in ("level", "slope", "alpha", "beta", "phi")}
    A, B, P = (g[None, :] for g in grid)
    for c in _by_length(np.array([len(x) for x in xs])):
        Z, n = _left([xs[i] for i in c])
        Z, scale = _unit(Z)
        rows, size = Z.shape
        live = np.searchsorted(-n, -np.arange(size), side="left")
        k0 = np.clip(n - 1, 1, lead)
        first = Z[:, 0]
        slope = (Z[np.arange(rows), np.minimum(k0, n - 1)] - first) / k0
        lev = np.repeat(first[:, None], A.shape[1], 1)
        slo = np.repeat(slope[:, None], A.shape[1], 1)
        sse = np.zeros_like(lev)
        for t in range(1, size):
            k = live[t]
            step = P * slo[:k]
            guess = lev[:k] + step
            e = Z[:k, t : t + 1] - guess
            sse[:k] += e * e
            lev[:k] = guess + A * e
            slo[:k] = step + B * e
        r, j = np.arange(rows), np.argmin(sse, 1)
        out["level"][c] = lev[r, j] * scale
        out["slope"][c] = slo[r, j] * scale
        out["alpha"][c], out["beta"][c], out["phi"][c] = A[0, j], B[0, j], P[0, j]
    return out


def _damped_ahead(
    level: np.ndarray, slope: np.ndarray, phi: np.ndarray, h: int
) -> np.ndarray:
    k = np.arange(1, h + 1)
    return level[:, None] + np.cumsum(phi[:, None] ** k, axis=1) * slope[:, None]


# The members on the model scale ----------------------------------------------


def _line(
    Z: np.ndarray, off: np.ndarray, n: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares intercept and slope on t = 0, 1, ... per row."""
    t = np.arange(Z.shape[1])[None, :] - off[:, None]
    inside = t >= 0
    mid = (n - 1) / 2.0
    mean = (Z * inside).sum(1) / n
    dt = np.where(inside, t - mid[:, None], 0.0)
    var = (dt * dt).sum(1)
    cov = (dt * (Z - mean[:, None])).sum(1)
    slope = np.where(var > 0, cov / np.where(var > 0, var, 1.0), 0.0)
    return mean - slope * mid, slope


def _ridge(Z: np.ndarray, off: np.ndarray, h: int, p: int) -> np.ndarray | None:
    """Direct ridge regression of the next ``h`` values on the last ``p``.

    None when no series is long enough: the member is then the last value.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    size = Z.shape[1]
    count = size - p - h + 1
    if count < 1:
        return None
    out = np.empty((len(Z), p, h))
    block = max(1, 4_000_000 // (count * p))  # rows at a time, to bound memory
    for a in range(0, len(Z), block):
        rows = Z[a : a + block]
        past = sliding_window_view(rows, p, axis=1)[:, :count]
        ahead = sliding_window_view(rows, h, axis=1)[:, p : p + count]
        now = past[:, :, -1:]
        ok = (np.arange(count)[None, :] >= off[a : a + block, None])[:, :, None]
        lags = past[:, :, :-1][:, :, ::-1] - now
        X = np.concatenate([np.ones_like(now), lags], axis=2) * ok
        Y = (ahead - now) * ok
        Xt = X.transpose(0, 2, 1)
        gram = Xt @ X
        diag = np.einsum("npp->np", gram).mean(1)
        lam = 0.1 * np.where(diag > 0, diag, 1.0) + 1e-8
        gram = gram + lam[:, None, None] * np.eye(p)[None]
        out[a : a + block] = np.linalg.solve(gram, Xt @ Y)
    return out


def _ridge_ahead(
    W: np.ndarray | None, last: np.ndarray, n: np.ndarray, h: int
) -> np.ndarray:
    now = last[:, -1:]
    if W is None:
        return np.repeat(now, h, 1)
    rows, p = last.shape
    x = np.concatenate([np.ones((rows, 1)), last[:, :-1][:, ::-1] - now], axis=1)
    lag = np.arange(p)[None, :]
    x = np.where((lag == 0) | (lag < n[:, None]), x, 0.0)
    return np.asarray(now + np.einsum("np,nph->nh", x, W))


def _log(x: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(x, 1e-10))


def filters_fit(windows: list[list[np.ndarray]], h: int, p: int) -> list[Pair]:
    """Smoothing, theta, damped trend, drift and ridge for several windows at once."""
    smooth: list[np.ndarray] = []
    trend: list[np.ndarray] = []
    parts = []
    for ys in windows:
        level = [np.exp(np.minimum(y, 700.0)) for y in ys]
        Z, off, n = _right(level)
        t = np.arange(Z.shape[1])[None, :] - off[:, None]
        rows = np.arange(len(ys))
        smooth += level
        part: dict[str, Any] = {"n": n, "y": np.array([y[-1] for y in ys])}
        logs = np.where(t >= 0, _log(Z), 0.0)
        for scale, V in (("level", Z), ("log", logs)):
            a, b = _line(V, off, n)
            twice = np.where(t >= 0, 2 * V - (a[:, None] + b[:, None] * t), 0.0)
            smooth += [twice[i, off[i] :] for i in rows]
            trend += [V[i, off[i] :] for i in rows]
            last, first = V[:, -1].copy(), V[rows, off]
            step = np.where(n > 1, (last - first) / np.maximum(n - 1, 1), 0.0)
            part[scale] = {"a": a, "b": b, "step": step, "last": last}
        tail = np.zeros((len(ys), p))
        w = min(p, logs.shape[1])
        tail[:, p - w :] = logs[:, logs.shape[1] - w :]
        part["ridge"], part["tail"] = _ridge(logs, off, h, p), tail
        parts.append(part)

    level_, alpha = _smooth(smooth)
    holt = _damped(trend, TREND, 4)
    out = []
    i = j = 0
    for part in parts:
        size = len(part["y"])
        par: dict[str, Any] = {"ses": alpha[i : i + size].copy()}
        sta: dict[str, Any] = {"y": part["y"], "n": part["n"].copy()}
        sta["ses"] = level_[i : i + size].copy()
        i += size
        for scale in ("level", "log"):
            d = part[scale]
            par[scale] = {k: d[k] for k in ("a", "b", "step")}
            par[scale]["theta"] = alpha[i : i + size].copy()
            sta[scale] = {"last": d["last"], "theta": level_[i : i + size].copy()}
            i += size
            for k in ("alpha", "beta", "phi"):
                par[scale][k] = holt[k][j : j + size].copy()
            for k in ("level", "slope"):
                sta[scale][k] = holt[k][j : j + size].copy()
            j += size
        par["ridge"], sta["tail"] = part["ridge"], part["tail"]
        out.append((par, sta))
    return out


def filters_forecast(par: dict, sta: dict, h: int) -> dict[str, np.ndarray]:
    k = np.arange(h)
    level: dict[str, np.ndarray] = {}
    logs: dict[str, np.ndarray] = {}
    level["ses"] = np.repeat(sta["ses"][:, None], h, 1)
    for scale, out in (("level", level), ("log", logs)):
        p, s = par[scale], sta[scale]
        line = p["a"][:, None] + p["b"][:, None] * (sta["n"][:, None] + k)
        out["theta"] = 0.5 * line + 0.5 * s["theta"][:, None]
        out["damped"] = _damped_ahead(s["level"], s["slope"], p["phi"], h)
        out["drift"] = s["last"][:, None] + p["step"][:, None] * (k + 1)
    logs["ridge_ar"] = _ridge_ahead(par["ridge"], sta["tail"], sta["n"], h)

    done = {"naive": np.repeat(sta["y"][:, None], h, 1)}
    for name, f in level.items():
        done[name] = np.log(np.maximum(f, 1e-300))
    for name, f in logs.items():
        value = np.exp(np.minimum(f, 700.0))
        done[name + "_log"] = np.log(np.maximum(value, 1e-300))
    return done


def filters_step(par: dict, sta: dict, y: np.ndarray, act: np.ndarray) -> None:
    level = np.exp(np.minimum(y, 700.0))
    logs = _log(level)
    sta["y"] = _if(act, y, sta["y"])
    sta["ses"] = _if(act, sta["ses"] + par["ses"] * (level - sta["ses"]), sta["ses"])
    for scale, z in (("level", level), ("log", logs)):
        p, s = par[scale], sta[scale]
        twice = 2 * z - (p["a"] + p["b"] * sta["n"])
        s["theta"] = _if(
            act, s["theta"] + p["theta"] * (twice - s["theta"]), s["theta"]
        )
        step = p["phi"] * s["slope"]
        guess = s["level"] + step
        e = z - guess
        s["level"] = _if(act, guess + p["alpha"] * e, s["level"])
        s["slope"] = _if(act, step + p["beta"] * e, s["slope"])
        s["last"] = _if(act, z, s["last"])
    shifted = np.concatenate([sta["tail"][:, 1:], logs[:, None]], 1)
    sta["tail"] = _if(act, shifted, sta["tail"])
    sta["n"] = sta["n"] + act


def steps_fit(name: str, ys: list[np.ndarray]) -> Pair:
    """``shrunk_drift``, ``median_drift`` and ``ar1_drift``: models of the steps."""
    n = np.array([len(y) for y in ys])
    size = max(int(n.max()) - 1, 1)
    D = np.full((len(ys), size), np.nan)
    for i, y in enumerate(ys):
        if len(y) > 1:
            D[i, size - len(y) + 1 :] = np.diff(y)
    last = np.array([y[-1] for y in ys])
    ok = np.isfinite(D)
    count = ok.sum(1)
    mean = np.where(count > 0, np.nansum(D, 1) / np.maximum(count, 1), 0.0)
    if name == "median_drift_log":
        step = np.zeros(len(ys))
        some = ok.any(1)
        step[some] = np.nanmedian(D[some], axis=1)
        return {"step": step}, {"last": last}
    if name == "shrunk_drift_log":
        spread = np.nansum((D - mean[:, None]) ** 2, 1) / np.maximum(count - 1, 1)
        noise = np.where(count > 1, spread, 0.0) / np.maximum(count, 1)
        keep = np.clip(1.0 - noise / np.maximum(mean * mean, 1e-300), 0.0, 1.0)
        return {"step": keep * mean}, {"last": last}
    x, y1 = D[:, :-1], D[:, 1:]
    both = np.isfinite(x) & np.isfinite(y1)
    pairs = both.sum(1)
    mx = np.where(both, x, 0).sum(1) / np.maximum(pairs, 1)
    my = np.where(both, y1, 0).sum(1) / np.maximum(pairs, 1)
    dx = np.where(both, x - mx[:, None], 0)
    dy = np.where(both, y1 - my[:, None], 0)
    var = (dx * dx).sum(1)
    slope = (dx * dy).sum(1) / np.where(var > 0, var, 1.0)
    phi = np.clip(np.where((var > 0) & (pairs >= 3), slope, 0.0), -0.9, 0.9)
    recent = np.where(count > 0, D[:, -1], 0.0)
    return {"step": mean, "phi": phi}, {"last": last, "recent": recent}


def steps_forecast(par: dict, sta: dict, h: int) -> np.ndarray:
    k = np.arange(1, h + 1)
    last, step = sta["last"][:, None], par["step"][:, None]
    if "phi" not in par:
        return np.asarray(last + step * k)
    ahead = step + par["phi"][:, None] ** k * (sta["recent"] - par["step"])[:, None]
    return np.asarray(last + np.cumsum(ahead, 1))


def steps_step(sta: dict, y: np.ndarray, act: np.ndarray) -> None:
    if "recent" in sta:
        sta["recent"] = _if(act, y - sta["last"], sta["recent"])
    sta["last"] = _if(act, y, sta["last"])


# A fixed shape times a level --------------------------------------------------


def _shape(x: np.ndarray, p: int) -> np.ndarray:
    """The mean ratio to a centred moving average over four cycles, shrunk to 1.

    Phase 0 is the first step after the end of ``x``.
    """
    n = len(x)
    if p <= 1 or n < 2 * p + 1 or np.any(x <= 1e-8):
        return np.ones(max(p, 1))
    run = np.concatenate([[0.0], np.cumsum(x)])
    mean = (run[p:] - run[:-p]) / p
    centred = 0.5 * (mean[:-1] + mean[1:]) if p % 2 == 0 else mean
    t = np.arange(len(centred)) + p // 2
    keep = min(len(centred), 4 * p)
    if keep < p:
        return np.ones(p)
    ratio = x[t[-keep:]] / centred[-keep:]
    phase = (t[-keep:] - n) % p
    count = np.bincount(phase, minlength=p)
    raw = np.bincount(phase, ratio, minlength=p) / count
    S = raw / raw.mean()
    dev = S - 1.0
    signal = float(dev @ dev) / p
    square = np.bincount(phase, ratio * ratio, minlength=p) / count
    var = np.maximum(square - raw**2, 0.0) * count / np.maximum(count - 1, 1)
    noise = float((var / count).mean())
    keep_ = max(0.0, 1.0 - noise / signal) if signal > 0 else 0.0
    return np.maximum(1.0 + keep_ * dev, 0.05)


def shape_fit(xs: list[np.ndarray], cycles: tuple[int, ...]) -> Pair:
    rows = len(xs)
    period = np.ones(rows, dtype=np.int64)
    shapes, levels = [], []
    for i, x in enumerate(xs):
        n = len(x)
        fits = [s for s in cycles if n // s >= 2]
        p = max(fits) if fits and not np.any(x <= 0) else 1
        S = _shape(x, p)
        period[i] = p
        shapes.append(S)
        levels.append(x / S[np.arange(-n, 0) % p])
    S = np.ones((rows, int(period.max())))
    for i, s in enumerate(shapes):
        S[i, : len(s)] = s
    fit = _damped(levels, SHAPE_TREND, 3)
    par = {"period": period, "shape": S}
    par.update({k: fit[k] for k in ("alpha", "beta", "phi")})
    sta = {k: fit[k] for k in ("level", "slope")}
    return par, sta


def shape_forecast(par: dict, sta: dict, clock: np.ndarray, h: int) -> np.ndarray:
    f = _damped_ahead(sta["level"], sta["slope"], par["phi"], h)
    phase = (np.arange(h)[None, :] + clock[:, None]) % par["period"][:, None]
    return np.asarray(f * np.take_along_axis(par["shape"], phase, 1))


def shape_step(
    par: dict, sta: dict, clock: np.ndarray, x: np.ndarray, act: np.ndarray
) -> None:
    z = x / par["shape"][np.arange(len(x)), clock % par["period"]]
    step = par["phi"] * sta["slope"]
    guess = sta["level"] + step
    e = z - guess
    sta["level"] = _if(act, guess + par["alpha"] * e, sta["level"])
    sta["slope"] = _if(act, step + par["beta"] * e, sta["slope"])


# ARIMA on a grid ---------------------------------------------------------------

THETA = np.linspace(-0.8, 0.95, 15)
AIRLINE_THETA = THETA[::2]
AIRLINE_SEASONAL = np.array([0.0, 0.5, 0.8, 0.97])


def _shows_season(x: np.ndarray, p: int) -> bool:
    dev = x - x.mean()
    power = float(dev @ dev)
    if power == 0:
        return False
    if p > 24:
        nfft = 1 << (2 * len(x) - 1).bit_length()
        f = np.fft.rfft(dev, nfft)
        r = np.fft.irfft(f * np.conj(f), nfft)[1 : p + 1] / power
    else:
        r = np.array([float(dev[k:] @ dev[:-k]) for k in range(1, p + 1)]) / power
    bound = np.sqrt((1 + 2 * np.sum(r[:-1] ** 2)) / len(x))
    return bool(abs(r[-1]) / bound > 1.6448536269514722)


def _airline_fit(Y: np.ndarray, n: np.ndarray, s: int) -> Pair:
    """(0,1,1)(0,1,1)s by conditional least squares on the grid."""
    rows, size = Y.shape
    t = np.arange(size)[None, :]
    valid = (t >= s + 1) & (t < n[:, None])
    W = np.zeros_like(Y)
    W[:, s + 1 :] = Y[:, s + 1 :] - Y[:, s:-1] - Y[:, 1:-s] + Y[:, : -s - 1]
    W = np.where(valid, W, 0.0)
    turns = -(-size // s)
    ends = n[:, None] + np.arange(-s - 1, 0)[None, :]
    best = np.full(rows, np.inf)
    par = {"theta": np.zeros(rows), "seasonal": np.zeros(rows)}
    sta = {
        "y": np.take_along_axis(Y, ends, 1),
        "e": np.zeros((rows, s + 1)),
        "e1": np.zeros(rows),
    }
    folded = np.zeros((rows, turns * s))
    for theta in AIRLINE_THETA:
        first = _lfilter(theta, W)
        folded[:, :size] = first
        cube = folded.reshape(rows, turns, s)
        for seasonal in AIRLINE_SEASONAL:
            E = first
            if seasonal:
                E = _lfilter(seasonal, cube).reshape(rows, -1)[:, :size]
            sse = (np.where(valid, E, 0.0) ** 2).sum(1)
            win = np.flatnonzero(sse < best)
            best[win] = sse[win]
            par["theta"][win], par["seasonal"][win] = theta, seasonal
            sta["e"][win] = E[win[:, None], ends[win]]
            sta["e1"][win] = first[win, n[win] - 1]
    return par, sta


def _airline_forecast(par: dict, sta: dict, s: int, h: int) -> np.ndarray:
    pad = np.zeros((len(par["theta"]), h))
    E, Y = np.concatenate([sta["e"], pad], 1), np.concatenate([sta["y"], pad], 1)
    a, b = par["theta"], par["seasonal"]
    for j in range(s + 1, s + 1 + h):
        w = -a * E[:, j - 1] - b * E[:, j - s] + a * b * E[:, j - s - 1]
        Y[:, j] = w + Y[:, j - 1] + Y[:, j - s] - Y[:, j - s - 1]
    return Y[:, s + 1 :]


def _airline_step(par: dict, sta: dict, s: int, y: np.ndarray, act: np.ndarray) -> None:
    Y, E = sta["y"], sta["e"]
    w = y - Y[:, s] - Y[:, 1] + Y[:, 0]
    e1 = w + par["theta"] * sta["e1"]
    e = e1 + par["seasonal"] * E[:, 1]
    sta["y"] = _if(act, np.concatenate([Y[:, 1:], y[:, None]], 1), Y)
    sta["e"] = _if(act, np.concatenate([E[:, 1:], e[:, None]], 1), E)
    sta["e1"] = _if(act, e1, sta["e1"])


def _ima_fit(Y: np.ndarray, n: np.ndarray) -> Pair:
    """(0,1,1) with drift. The errors are ``a - drift * b``, both filtered."""
    rows, size = Y.shape
    t = np.arange(size)[None, :]
    valid = (t >= 1) & (t < n[:, None])
    W = np.zeros_like(Y)
    W[:, 1:] = Y[:, 1:] - Y[:, :-1]
    W = np.where(valid, W, 0.0)
    one = valid.astype(np.float64)
    best = np.full(rows, np.inf)
    par = {"theta": np.zeros(rows), "drift": np.zeros(rows)}
    sta = {k: np.zeros(rows) for k in ("a", "b")}
    sta["y"] = Y[np.arange(rows), n - 1].copy()
    for theta in THETA:
        A, B = _lfilter(theta, W), _lfilter(theta, one)
        a, b = np.where(valid, A, 0.0), np.where(valid, B, 0.0)
        ab = (a * b).sum(1)
        drift = ab / np.maximum((b * b).sum(1), 1e-300)
        sse = (a * a).sum(1) - drift * ab
        win = np.flatnonzero(sse < best)
        best[win] = sse[win]
        par["theta"][win], par["drift"][win] = theta, drift[win]
        sta["a"][win] = A[win, n[win] - 1]
        sta["b"][win] = B[win, n[win] - 1]
    return par, sta


def _ima_forecast(par: dict, sta: dict, h: int) -> np.ndarray:
    drift = par["drift"]
    first = sta["y"] + drift - par["theta"] * (sta["a"] - drift * sta["b"])
    return np.asarray(first[:, None] + drift[:, None] * np.arange(h)[None, :])


def _ima_step(par: dict, sta: dict, y: np.ndarray, act: np.ndarray) -> None:
    sta["a"] = _if(act, (y - sta["y"]) + par["theta"] * sta["a"], sta["a"])
    sta["b"] = _if(act, 1.0 + par["theta"] * sta["b"], sta["b"])
    sta["y"] = _if(act, y, sta["y"])


def arima_fit(xs: list[np.ndarray], cycles: tuple[int, ...]) -> list[Pair]:
    """One group of series per season length, model and similar length."""
    lengths = cycles or (1,)
    n = np.array([len(x) for x in xs])
    period = np.where(n >= 3 * lengths[-1] + 2, lengths[-1], lengths[0])
    seasonal = np.array(
        [
            p >= 2 and len(x) >= 3 * p + 2 and _shows_season(x, p)
            for x, p in zip(xs, period.tolist(), strict=True)
        ]
    )
    groups = []
    for p in np.unique(period):
        for flag in (True, False):
            rows = np.flatnonzero((seasonal == flag) & (period == p))
            for c in _by_length(n[rows]) if len(rows) else []:
                at = rows[c]
                Y, size = _left([xs[i] for i in at])
                par, sta = _airline_fit(Y, size, int(p)) if flag else _ima_fit(Y, size)
                par.update(rows=at, period=int(p) if flag else 0)
                groups.append((par, sta))
    return groups


def arima_forecast(groups: list[Pair], rows: int, h: int) -> np.ndarray:
    out = np.empty((rows, h))
    for par, sta in groups:
        p = par["period"]
        out[par["rows"]] = (
            _airline_forecast(par, sta, p, h) if p else _ima_forecast(par, sta, h)
        )
    return out


def arima_step(groups: list[Pair], x: np.ndarray, act: np.ndarray) -> None:
    for par, sta in groups:
        i, p = par["rows"], par["period"]
        if p:
            _airline_step(par, sta, p, x[i], act[i])
        else:
            _ima_step(par, sta, x[i], act[i])


# The last cycle, and its level times a shape ------------------------------------


def cycle_fit(xs: list[np.ndarray], cycles: tuple[int, ...]) -> dict[str, Any]:
    """The longest cycle that fits, for the naive (once) and the level (twice)."""
    again = [max([p for p in cycles if len(x) >= p] or [1]) for x in xs]
    period, shapes = [], []
    for x in xs:
        p = max([p for p in cycles if len(x) >= 2 * p] or [0])
        period.append(p)
        if p:
            k = min(3, len(x) // p)
            shape = x[len(x) - k * p :].reshape(k, p).mean(0)
            mean = shape.mean()
            shapes.append(shape / mean if mean > 0 else np.ones(p))
        else:
            shapes.append(np.ones(1))
    S = np.ones((len(xs), max(*period, 1, 1)))
    for i, s in enumerate(shapes):
        S[i, : len(s)] = s
    return {"again": np.array(again), "period": np.array(period), "shape": S}


def cycle_forecast(
    par: dict, tail: np.ndarray, clock: np.ndarray, h: int
) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(h)
    width = tail.shape[1]
    naive, level = np.empty((len(tail), h)), np.empty((len(tail), h))
    for i, row in enumerate(tail):
        q, p = int(par["again"][i]), int(par["period"][i])
        naive[i] = row[width - q + k % q]
        if p:
            shape = par["shape"][i, :p]
            level[i] = row[width - p :].mean() * shape[(k + int(clock[i])) % p]
        else:
            level[i] = row[-1]
    return naive, level


# Holt-Winters --------------------------------------------------------------------


def _winters_grid() -> np.ndarray:
    a, r, g, p = (
        v.ravel()
        for v in np.meshgrid(
            [0.05, 0.2, 0.5],
            [0.02, 0.15],
            [0.05, 0.15, 0.3],
            [0.9, 0.98],
            indexing="ij",
        )
    )
    return np.stack([a, a * r, g, p])


WINTERS = _winters_grid()


def winters_fit(ys: list[np.ndarray], p: int, blank: bool) -> Pair:
    """Damped Holt-Winters on up to twelve whole cycles.

    ``blank`` starts the season at zero, for a series whose figure is already
    out. A series with fewer than two cycles is left to the last value.
    """
    rows = len(ys)
    turns = np.array([min(len(y) // p, 12) for y in ys])
    ok = turns >= 2
    par: dict[str, Any] = {"period": p, "ok": ok}
    par.update({k: np.zeros(rows) for k in ("alpha", "beta", "gamma", "phi")})
    sta = {
        "level": np.zeros(rows),
        "slope": np.zeros(rows),
        "season": np.zeros((rows, p)),
    }
    if not ok.any():
        return par, sta
    at = np.flatnonzero(ok)
    at = at[np.argsort(-turns[at])]  # rows still running form a prefix
    size = int(turns[at].max()) * p
    Y = np.zeros((len(at), size))
    off = size - turns[at] * p
    for i, j in enumerate(at):
        Y[i, off[i] :] = ys[j][len(ys[j]) - turns[j] * p :]
    r = np.arange(len(at))
    one = np.stack([Y[i, off[i] : off[i] + p] for i in r])
    two = np.stack([Y[i, off[i] + p : off[i] + 2 * p] for i in r])
    mean = one.mean(1)
    slope = (two.mean(1) - mean) / p
    first = one - (mean[:, None] + slope[:, None] * (np.arange(p) - (p - 1) / 2.0))
    first = first - first.mean(1, keepdims=True)
    if blank:
        first = np.zeros_like(first)
    A, B, G, P = (g[None, :] for g in WINTERS)
    points = A.shape[1]
    lev = np.repeat((mean + slope * (p - 1) / 2.0)[:, None], points, 1)
    slo = np.repeat(slope[:, None], points, 1)
    S = np.ascontiguousarray(np.repeat(first.T[:, :, None], points, 2))
    sse = np.zeros((len(at), points))
    live = np.searchsorted(off + p, np.arange(size), side="right")
    for t in range(int(off.min()) + p, size):
        k = live[t]
        now = S[t % p, :k]
        step = P * slo[:k]
        guess = lev[:k] + step
        e = Y[:k, t : t + 1] - guess - now
        sse[:k] += e * e
        lev[:k] = guess + A * e
        slo[:k] = step + B * e
        now += G * e
    win = np.argmin(sse, 1)
    for name, g in zip(("alpha", "beta", "gamma", "phi"), WINTERS, strict=True):
        par[name][at] = g[win]
    sta["level"][at], sta["slope"][at] = lev[r, win], slo[r, win]
    sta["season"][at] = S[:, r, win].T
    return par, sta


def winters_forecast(par: dict, sta: dict, clock: np.ndarray, h: int) -> np.ndarray:
    f = _damped_ahead(sta["level"], sta["slope"], par["phi"], h)
    slot = (clock[:, None] + np.arange(h)[None, :]) % par["period"]
    return np.asarray(f + np.take_along_axis(sta["season"], slot, 1))


def winters_step(
    par: dict, sta: dict, clock: np.ndarray, z: np.ndarray, act: np.ndarray
) -> None:
    act = act & par["ok"]
    r, slot = np.arange(len(z)), clock % par["period"]
    now = sta["season"][r, slot]
    step = par["phi"] * sta["slope"]
    guess = sta["level"] + step
    e = np.where(act, z - guess - now, 0.0)
    sta["level"] = _if(act, guess + par["alpha"] * e, sta["level"])
    sta["slope"] = _if(act, step + par["beta"] * e, sta["slope"])
    sta["season"] = sta["season"].copy()
    sta["season"][r, slot] = now + par["gamma"] * e
