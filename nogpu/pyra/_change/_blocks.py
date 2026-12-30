"""Short blocks of rows, what they look like, and which segments look alike."""

from __future__ import annotations

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    """Bring columns in extreme units near one, by an exact power of two.

    Squares of the values must fit in a float64, and a spread below 1e-14 counts
    as constant. Neither should depend on the unit a sensor reports in.
    """
    peak = np.abs(x).max(0)
    far = (peak > 1e100) | ((peak < 1e-6) & (peak > 0))
    if not far.any():
        return x
    scaled: np.ndarray = np.ldexp(x, np.where(far, -np.frexp(peak)[1], 0))
    return scaled


def describe(x: np.ndarray, step: int) -> np.ndarray:
    """Level, movement and spread of every block of ``step`` rows, per channel."""
    x = x - x.mean(0)
    x = np.clip(x / np.maximum(x.std(0), 1e-14), -8.0, 8.0)
    start = np.arange(0, len(x), step)
    sizes = np.diff(np.r_[start, len(x)])[:, None]

    def average(a: np.ndarray) -> np.ndarray:
        return np.asarray(np.add.reduceat(a, start, axis=0) / sizes)

    mean = average(x)
    dx = np.diff(x, axis=0, prepend=x[:1])
    activity = np.sqrt(average(dx * dx))
    spread = np.sqrt(np.maximum(0, average(x * x) - mean * mean))
    features = np.column_stack((mean, activity, spread))
    scale = features.std(0)
    features = (features - features.mean(0)) / np.maximum(scale, 0.08)
    return np.clip(features, -5.0, 5.0)


def movement(x: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Size of the move from each block start to the next, and the channel scales."""
    scale = np.maximum(x.std(0), 1e-14)
    delta = np.diff(x[::step], axis=0) / scale
    return np.sqrt(np.mean(delta * delta, axis=1)), scale


def is_quiet(move: np.ndarray) -> bool:
    """Whether the channels mostly hold still between a few jumps."""
    return bool(np.mean(move) < 0.1 or np.median(move) < 1e-10)


def states(f: np.ndarray, cuts: np.ndarray, tolerance: float) -> np.ndarray:
    """Give segments that look alike the same number, longest segments first."""
    start = np.r_[0, cuts]
    count = np.diff(np.r_[start, len(f)])[:, None]
    means = np.add.reduceat(f, start, axis=0) / count
    spread = np.sqrt(
        np.maximum(np.add.reduceat(f * f, start, axis=0) / count - means**2, 0)
    )
    v = np.column_stack((means, spread))
    ids = np.empty(len(start), dtype=int)
    centres = np.empty_like(v)
    weights = np.zeros(len(v))
    used = 0
    for i in np.argsort(-count[:, 0], kind="stable"):
        nearest = used
        if used:
            distance = np.mean((centres[:used] - v[i]) ** 2, axis=1)
            closest = int(distance.argmin())
            if distance[closest] <= tolerance:
                nearest = closest
        if nearest == used:
            centres[used] = v[i]
            used += 1
        ids[i] = nearest
        weights[nearest] += count[i, 0]
        centres[nearest] += (v[i] - centres[nearest]) * count[i, 0] / weights[nearest]
    return first_seen(ids)


def first_seen(ids: np.ndarray) -> np.ndarray:
    """Renumber labels 0, 1, 2, ... in the order in which they first appear."""
    _, position, inverse = np.unique(ids, return_index=True, return_inverse=True)
    return np.asarray(np.argsort(np.argsort(position))[inverse])


def pick_peaks(height: np.ndarray, candidates: np.ndarray, radius: int) -> np.ndarray:
    """The highest candidates first, dropping any within ``radius`` of a pick."""
    blocked = np.zeros(len(height), bool)
    chosen = []
    for j in candidates[np.argsort(-height[candidates], kind="stable")]:
        if not blocked[j]:
            chosen.append(j)
            blocked[max(0, j - radius) : j + radius + 1] = True
    return np.array(sorted(chosen), dtype=int)


def refine(x: np.ndarray, locations: np.ndarray, step: int) -> np.ndarray:
    """Move each boundary to the exact row of a clear jump in level nearby."""
    if not len(locations):
        return locations
    distance = np.diff(np.r_[0, locations, len(x)])
    h = min(8 * step, int(distance.min()) // 2)
    if h < 3:
        return locations
    # Cumulative sums compare every split inside the window at once.
    patches = x[locations[:, None] + np.arange(-h, h)]
    centred = patches - patches.mean(1, keepdims=True)
    scale = np.sum(centred**2, axis=1)
    contrast = np.cumsum(centred, axis=1)[:, :-1]
    t = np.arange(1, 2 * h)
    gain = (
        (contrast**2 / np.maximum(scale[:, None], 1e-24)).mean(2)
        * 2
        * h
        / (t * (2 * h - t))
    )
    shift = gain.argmax(1) + 1 - h
    return np.asarray(locations + np.where(gain.max(1) > 0.70, shift, 0))
