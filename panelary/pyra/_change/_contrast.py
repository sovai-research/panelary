"""What the other splits leave: one channel that holds still, or few rows.

Compare what lies left and right of every block, over windows that double in
length, and keep the clearest peaks.
"""

from __future__ import annotations

import numpy as np

from panelary.pyra._array import prefix
from panelary.pyra._change._blocks import (
    describe,
    is_quiet,
    movement,
    pick_peaks,
    refine,
    states,
)


def _features(x: np.ndarray, step: int) -> np.ndarray:
    if x.shape[1] > 1 or len(x) < 64 or x.std() == 0:
        return describe(x, step)
    # Two rhythms can share their level, spread and roughness. Compare the local
    # spectra of a single channel that moves, whatever phase it is in.
    z = (x[:, 0] - x.mean()) / x.std()
    if np.mean(np.abs(np.diff(z))) < 0.04:
        return describe(x, step)
    w = min(256, 2 * int(np.sqrt(len(z))))
    padded = np.pad(z, (w // 2, w - 1 - w // 2), mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(padded, w)[::step]
    power = np.abs(np.fft.rfft(patches * np.hanning(w)))[:, 1:]
    return np.asarray((power - power.mean(0)) / np.maximum(power.std(0), 0.01))


def _scan(f: np.ndarray, minimum: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(f)
    sums = prefix(f)
    squares = prefix(f * f)
    peak = np.zeros(n)
    width = np.zeros(n, dtype=int)
    h = min(minimum, max(2, n // 6))
    while 2 * h <= n:
        # Squared differences of means and of spreads, over the noise and capped.
        # A few telling channels count in a wide recording.
        mean = (sums[h:] - sums[:-h]) / h
        var = (squares[h:] - squares[:-h]) / h - mean * mean
        np.maximum(var, 0, out=var)
        spread = np.sqrt(var)
        location = (mean[h:] - mean[:-h]) ** 2
        dispersion = (spread[h:] - spread[:-h]) ** 2
        energy = np.minimum(4.0, (location + dispersion) / (0.18 + var[h:] + var[:-h]))
        power = energy.mean(1) + 0.10 * energy.max(1)
        strength = power / (0.15 + 1.5 * np.median(power) + 2 / h)
        inside = slice(h, n - h + 1)
        take = strength > peak[inside]
        width[inside][take] = h
        np.maximum(peak[inside], strength, out=peak[inside])
        h *= 2
    middle = peak[1:-1]
    candidates = (middle > peak[:-2]) & (middle >= peak[2:]) & (middle > 1)
    blocked = np.zeros(n, bool)
    chosen = []
    found = np.flatnonzero(candidates) + 1
    for j in found[np.argsort(-peak[found], kind="stable")]:
        if not blocked[j]:
            chosen.append(j)
            radius = max(2, int(width[j] * 0.85))
            blocked[max(0, j - radius) : j + radius + 1] = True
    return np.array(sorted(chosen), dtype=int), peak, width


def _plateaus(move: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boundary blocks where a channel that holds still jumps."""
    score = np.r_[0.0, move / max(0.05, 3 * np.median(move))]
    middle = score[1:-1]
    peaks = (middle >= score[:-2]) & (middle > score[2:]) & (middle > 1)
    radius = min(6, max(1, len(score) // 12))
    return pick_peaks(score, np.flatnonzero(peaks) + 1, radius), score


def split(
    x: np.ndarray, step: int, extra: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Boundaries, the state of each segment, and each boundary's width and strength."""
    f = _features(x, step)
    if extra is not None:
        f = np.column_stack((f, extra))
    tolerance = 0.22
    move, _ = movement(x, step)
    if is_quiet(move):
        cuts, score = _plateaus(move)
        width = np.ones(len(f), int)
        tolerance = 0.01
        # The block a jump falls in belongs to neither side.
        f = f.copy()
        f[cuts - 1] = f[np.clip(cuts - 2, 0, len(f) - 1)]
        f[cuts] = f[np.clip(cuts + 1, 0, len(f) - 1)]
    elif x.shape[1] == 1:
        cuts, score, width = _scan(f, 32)
    else:
        cuts, score, width = _scan(f, 16)
        # Bursts give many short contrasts, so ask more of each.
        ratio = np.quantile(move, 0.95) / np.median(move)
        cuts = cuts[score[cuts] > 1 + np.clip(ratio - 1.8, 0, 1)]
    labels = states(f, cuts, tolerance)
    return refine(x, cuts * step, step), labels, width[cuts] * step, score[cuts]
