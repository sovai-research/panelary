"""The front end: put each series on a scale where simple methods work.

1. A positive series gets a Box-Cox transform whose power is chosen by Guerrero's
   rule (1993): the power that makes the spread of a block of points least
   dependent on its level.
2. For each season length that passes a 90% autocorrelation test, an additive
   seasonal figure is estimated on that scale from the last ten cycles, less a
   centred moving average, and shrunk towards zero (James-Stein).
3. The rest goes to the log scale, where the trend members run.

A series with a value at or below zero skips the transform and the log. Everything
is estimated once and then frozen; only the seasonal clock moves on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CYCLES = 10  # the seasonal figure reads this many cycles
WAVES = 12  # sine and cosine pairs for a season that is not a whole number
POWERS = np.linspace(0.0, 1.0, 21)
FLOOR = 1e-10  # a later zero in a positive series is lifted to this


def boxcox(x: np.ndarray, lam: float) -> np.ndarray:
    return np.log(x) if lam == 0 else (np.power(x, lam) - 1.0) / lam


def boxcox_inv(z: np.ndarray, lam: float) -> np.ndarray:
    if lam == 0:
        return np.exp(np.minimum(z, 700.0))
    return np.power(np.maximum(lam * z + 1.0, 1e-12), 1.0 / lam)


def _waves(t: np.ndarray, period: float, pairs: int) -> np.ndarray:
    w = 2.0 * np.pi * np.outer(t, np.arange(1, pairs + 1)) / period
    out = np.empty((len(t), 2 * pairs))
    out[:, 0::2], out[:, 1::2] = np.sin(w), np.cos(w)
    return out


@dataclass(frozen=True)
class Season:
    """One seasonal figure, read at clock times counted from the fitted history."""

    period: float
    figure: np.ndarray | None = None  # a whole-number period: one value per phase
    beta: np.ndarray | None = None  # any other period: sine and cosine weights

    def at(self, t: np.ndarray) -> np.ndarray:
        if self.figure is not None:
            return self.figure[t % len(self.figure)]
        assert self.beta is not None
        return _waves(t, self.period, len(self.beta) // 2) @ self.beta


@dataclass(frozen=True)
class Front:
    """The frozen front end of one series. ``lam`` is None without a transform."""

    n: int
    lam: float | None
    seasons: tuple[Season, ...]

    def inverse(self, y: np.ndarray, start: int) -> np.ndarray:
        """Model scale to data scale, for steps from clock time ``start``."""
        z = y
        if self.lam:
            z = boxcox(np.exp(np.minimum(y, 700.0)), self.lam)
        t = np.arange(start, start + y.shape[-1])
        for s in self.seasons:
            z = z + s.at(t)
        return z if self.lam is None else boxcox_inv(z, self.lam)

    def forward(self, x: float, t: int) -> float:
        """One new observation at clock time ``t`` onto the model scale."""
        value = np.array([x], dtype=np.float64)
        z = value if self.lam is None else boxcox(np.maximum(value, FLOOR), self.lam)
        for s in self.seasons:
            z = z - s.at(np.array([t]))
        return float((np.log(boxcox_inv(z, self.lam)) if self.lam else z)[0])


def _shrink(s: np.ndarray, noise: float, dim: int, c: float) -> np.ndarray:
    total = float(s @ s)
    if total <= 0 or dim <= 2:
        return s
    return s * max(0.0, 1.0 - c * (dim - 2) * noise / total)


def _is_seasonal(Z: np.ndarray, n: np.ndarray, off: np.ndarray, p: int) -> np.ndarray:
    """The 90% test on the autocorrelation at lag ``p``, for every row."""
    size = Z.shape[1]
    inside = np.arange(size)[None, :] >= off[:, None]
    mean = np.where(inside, Z, 0.0).sum(1) / n
    dev = np.where(inside, Z - mean[:, None], 0.0)
    power = (dev * dev).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if p > 12:
            nfft = 1 << int(2 * size - 1).bit_length()
            f = np.fft.rfft(dev, nfft, axis=1)
            auto = np.fft.irfft(f.real * f.real + f.imag * f.imag, nfft, axis=1)
            r = auto[:, 1 : p + 1] / power[:, None]
        else:
            lagged = [(dev[:, k:] * dev[:, :-k]).sum(1) for k in range(1, p + 1)]
            r = np.stack(lagged, 1) / power[:, None]
        bound = 1.645 / np.sqrt(n) * np.sqrt(1.0 + 2.0 * np.sum(r[:, :-1] ** 2, 1))
        return (power != 0) & (np.abs(r[:, -1]) > bound)


def _detrend(
    Z: np.ndarray, n: np.ndarray, p: int, last: float
) -> tuple[np.ndarray, int, np.ndarray]:
    """Rows less their centred moving average, on the last ``last`` points.

    Returns the values (NaN outside a row's span), the column the block starts at
    and how many values each row has.
    """
    rows, size = Z.shape
    w = np.r_[0.5, np.ones(p - 1), 0.5] / p if p % 2 == 0 else np.ones(p) / p
    half = len(w) // 2
    count = n - half - np.maximum(half, n - half - int(round(last)))
    width = int(count.max())
    start = size - half - width
    block = np.ascontiguousarray(Z[:, start - half :])
    wide = block.shape[1]
    mean = np.convolve(block.ravel(), w, mode="valid")
    mean = np.concatenate([mean, np.zeros(rows * wide - len(mean))])
    out = block[:, half : half + width] - mean.reshape(rows, wide)[:, :width]
    out[np.arange(width)[None, :] < (width - count)[:, None]] = np.nan
    return out, start, count


def _figures(
    Z: np.ndarray, n: np.ndarray, off: np.ndarray, p: int, c: float
) -> np.ndarray:
    """A shrunk seasonal figure per row, for a whole-number period."""
    rows = len(Z)
    dev, start, _ = _detrend(Z, n, p, CYCLES * p)
    width = dev.shape[1]
    phase = (start - off) % p
    turns = -(-(width + p - 1) // p)
    flat = np.full((rows, turns * p), np.nan)
    flat[np.arange(rows)[:, None], phase[:, None] + np.arange(width)[None, :]] = dev
    R = flat.reshape(rows, turns, p)
    ok = np.isfinite(R)
    count = ok.sum(1)
    order = np.sort(R, 1)  # NaN last
    i, j = np.arange(rows)[:, None], np.arange(p)[None, :]
    middle = [order[i, (count - 1) // 2, j], order[i, count // 2, j]]
    median = np.mean(np.stack(middle), 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(ok, R, 0.0).sum(1) / count
        var = np.where(ok, (R - mean[:, None, :]) ** 2, 0.0).sum(1) / (count - 1)
        noise = var / count
    fig = median - median.mean(1, keepdims=True)
    if p >= 4:
        fin = np.isfinite(noise)
        worst = np.where(fin, noise, -np.inf).max(1)
        fill = np.where(fin.any(1), worst, 0.0)[:, None]
        # The variance of a median is about pi / 2 times that of a mean.
        noise = (np.where(fin, noise, fill) * (np.pi / 2)).mean(1)
        total = np.matmul(fig[:, None, :], fig[:, :, None])[:, 0, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            f = 1.0 - c * (p - 1 - 2) * noise / total
        f = np.where(f > 0.0, f, 0.0)
        fig = np.where((total > 0)[:, None], fig * f[:, None], fig)
    fig[(count == 0).any(1)] = 0.0
    return fig


def _wave_weights(
    Z: np.ndarray, n: np.ndarray, period: float, c: float, table: np.ndarray
) -> list[np.ndarray]:
    """Shrunk sine and cosine weights per row, for any other period."""
    p = int(round(period))
    dev, _, count = _detrend(Z, n, p, CYCLES * period)
    out = []
    for row, size, k in zip(dev, n, count, strict=True):
        d = row[len(row) - k :]
        stop = int(size) - p // 2
        pairs = max(1, min(WAVES, (int(k) - 2) // 4))
        X = np.ascontiguousarray(table[stop - k : stop, : 2 * pairs])
        inv = np.linalg.inv(X.T @ X)
        beta = inv @ (X.T @ d)
        e = d - X @ beta
        s2 = float(e @ e) / max(int(k) - 2 * pairs, 1)
        noise = s2 * float(np.mean(np.diag(inv)))
        out.append(_shrink(beta, noise, 2 * pairs, c))
    return out


def _powers(X: np.ndarray, n: np.ndarray, block: int) -> np.ndarray:
    """Guerrero's Box-Cox power for every row of a right-aligned positive panel."""
    lam = np.ones(len(X))
    blocks = n // block
    for v in np.unique(blocks[blocks >= 2]):
        g = np.flatnonzero(blocks == v)
        B = X[g, X.shape[1] - v * block :].reshape(len(g), v, block)
        mean, sd = B.mean(2), B.std(2, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            ratio = sd[:, None, :] / mean[:, None, :] ** (1.0 - POWERS[None, :, None])
            cv = ratio.std(2, ddof=1) / ratio.mean(2)
        best = np.where(np.isnan(cv), np.inf, cv).argmin(1)
        lam[g] = np.where(np.isfinite(cv).any(1), POWERS[best], 1.0)
    return lam


def fit_front(
    xs: list[np.ndarray], h: int, m: int, periods: tuple[float, ...], shrink: float
) -> list[tuple[Front, np.ndarray]]:
    """The front end of every series and its history on the model scale."""
    n = np.array([len(x) for x in xs])
    size = int(n.max())
    off = size - n
    X = np.ones((len(xs), size))
    X[np.arange(size)[None, :] >= off[:, None]] = np.concatenate(xs)
    positive: np.ndarray = np.asarray((X > 0).all(1))
    lam = np.zeros(len(xs))
    if periods:  # without a season the power cancels out, so 0 will do
        lam[positive] = _powers(X[positive], n[positive], max(m, 2))
    Z = X.copy()
    for power in np.unique(lam[positive]):
        g = np.flatnonzero(positive & (lam == power))
        Z[g] = boxcox(X[g], float(power))

    seasons: list[list[Season]] = [[] for _ in xs]
    for period in periods:
        p = int(round(period))
        g = np.flatnonzero(n >= 3 * p)
        if len(g):
            g = g[_is_seasonal(Z[g], n[g], off[g], p)]
        if not len(g):
            continue
        if period == p:
            fig = _figures(Z[g], n[g], off[g], p, shrink)
            clock = (np.arange(size)[None, :] - off[g][:, None]) % p
            Z[g] = Z[g] - fig[np.arange(len(g))[:, None], clock]
            for i, f in zip(g, fig, strict=True):
                seasons[i].append(Season(p, figure=f.copy()))
        else:
            table = _waves(np.arange(size + h), period, WAVES)
            for i, beta in zip(
                g, _wave_weights(Z[g], n[g], period, shrink, table), strict=True
            ):
                design = np.ascontiguousarray(table[: n[i], : len(beta)])
                Z[i, off[i] :] = Z[i, off[i] :] - design @ beta
                seasons[i].append(Season(period, beta=beta))

    for power in np.unique(lam[positive]):
        if power != 0:
            g = np.flatnonzero(positive & (lam == power))
            Z[g] = np.log(boxcox_inv(Z[g], float(power)))
    return [
        (
            Front(int(n[i]), float(lam[i]) if positive[i] else None, tuple(seasons[i])),
            Z[i, off[i] :].copy(),
        )
        for i in range(len(xs))
    ]
