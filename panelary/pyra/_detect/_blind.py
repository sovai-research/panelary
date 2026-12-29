"""Score one channel against itself, with nothing known to be normal."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from panelary.pyra._array import prefix


def find_period(x: np.ndarray) -> int:
    """The lag at which the start of ``x`` repeats best, or 1 if none does."""
    z = x[:16384]
    z = z - z.mean()
    n = len(z)
    if n < 24 or not z.any():
        return 1
    length = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(z, length)
    cov = np.fft.irfft(abs(spectrum) ** 2, length)[: min(n // 3, 513)]
    corr = cov / cov[0]
    inner = corr[1:-1]
    peaks = (
        np.flatnonzero((inner > corr[:-2]) & (inner >= corr[2:]) & (inner > 0.25)) + 1
    )
    if not peaks.size:
        return 1
    return int(peaks[np.argmax(corr[peaks])])


def _calibrate(x: np.ndarray, shrink: float) -> tuple[np.ndarray, np.ndarray]:
    """Median and spread along the last axis, from at most 4,096 samples."""
    n = x.shape[-1]
    sub = x[..., :: max(1, (n + 4095) // 4096)]
    last = sub.shape[-1] - 1
    at = [last // 4, last // 2, 3 * last // 4]
    q = np.partition(sub, at, axis=-1)[..., at]
    scale = np.maximum((q[..., 2] - q[..., 0]) / 1.349, sub.std(-1) * shrink)
    return q[..., 1], np.maximum(scale, 1e-10)


def _features(
    x: np.ndarray, period: int, widths: Sequence[int]
) -> Iterator[tuple[int, np.ndarray | None, np.ndarray]]:
    """Level, movement and seasonal movement: per reading, then per window."""
    rows = [x, np.abs(np.diff(x, prepend=x[0]))]
    if period > 1:
        seasonal = np.zeros_like(x)
        seasonal[period:] = np.abs(x[period:] - x[:-period])
        rows.append(seasonal)
    yield 1, None, np.vstack(rows)
    totals = prefix(np.vstack([*rows, x * x]).T).T
    for w in widths:
        stride = max(1, w // 8)
        f = (totals[:, w::stride] - totals[:, :-w:stride]) / w
        # The last row holds the mean square: turn it into a spread.
        f[-1] = np.sqrt(np.maximum(0, f[-1] - f[0] ** 2))
        yield w, np.arange(f.shape[1]) * stride + (w - 1) / 2, f


def _waveform(z: np.ndarray, period: int, grid: np.ndarray) -> np.ndarray:
    """How rare the local spectrum is: finds a new shape of the same size."""
    w = min(len(z) // 8, max(16, min(256, period * 2)))
    stride = max(1, w // 6)
    windows = np.lib.stride_tricks.sliding_window_view(z, w)[::stride]
    power = np.log1p(np.abs(np.fft.rfft(windows * np.hanning(w)))[:, 1:])
    centre, scale = _calibrate(power.T, 0.25)
    power -= centre
    power /= np.maximum(scale, 1e-6)
    strength = np.sqrt(np.einsum("ij,ij->i", power, power))
    c, s = _calibrate(strength, 0.14)
    rarity = np.log1p(np.maximum(0, (strength - c) / s))
    return np.interp(grid, np.arange(len(rarity)) * stride + w // 2, rarity)


def score_blind(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Score, winning window width, period and the three parts of the score."""
    location, scale = _calibrate(x, 0.12)
    z = (x - location) / scale
    period = find_period(z)
    widths = sorted(
        w
        for w in {4, 16, 64, 256, period // 2, period, 2 * period}
        if 1 < w <= len(x) // 5
    )
    grid = np.arange(len(x), dtype=float)
    strongest = np.ones(len(x), int)
    fine = total = np.zeros(len(x))
    for w, centres, f in _features(z, period, widths):
        centre, denom = _calibrate(f, 0.2)
        f -= centre[:, None]
        f /= np.maximum(denom[:, None], 1e-8)
        strength = np.sqrt(np.einsum("ij,ij->j", f, f) / len(f))
        a, b = _calibrate(strength, 0.12)
        score = np.maximum(0, (strength - a) / max(0.3, float(b)))
        if centres is None:
            fine, total = score, score.copy()
            continue
        score = np.interp(grid, centres, score, left=0, right=0)
        strongest[score > total] = w
        np.maximum(total, score, out=total)
    shape = _waveform(z, period, grid) if len(x) >= 128 else np.zeros(len(x))
    parts = np.column_stack((np.log1p(total), 0.32 * np.log1p(fine), 0.5 * shape))
    return parts.sum(1), strongest, period, parts
