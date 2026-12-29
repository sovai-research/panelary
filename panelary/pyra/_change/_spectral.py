"""One moving channel: the best split of its short Fourier spectra.

A penalised optimal partition of square-root magnitudes in windows of 128 rows,
then Ward merging, so that a rhythm that comes back gets its old number.
"""

from __future__ import annotations

import numpy as np

from panelary.pyra._array import prefix
from panelary.pyra._change._blocks import refine

#: Rows between two windows, and the lengths this split was built for.
STEP = 64
ROWS = (512, 32768)


def _partition(f: np.ndarray, minimum: int, penalty: float) -> np.ndarray:
    # Up to a constant, the squared error left by a split is minus the sum of
    # each segment's squared total over its length.
    n, d = f.shape
    sums = prefix(f)
    best = np.full(n + 1, -np.inf)
    best[0] = penalty
    previous = np.zeros(n + 1, int)
    index = np.arange(n + 1)
    for end in range(minimum, n + 1):
        j = end - minimum + 1
        diff = sums[end] - sums[:j]
        gain = np.einsum("ij,ij->i", diff, diff) / (d * (end - index[:j]))
        values = best[:j] + gain
        k = values.argmax()
        previous[end] = k
        best[end] = values[k] - penalty
    edges = [n]
    while edges[-1]:
        edges.append(previous[edges[-1]])
    return np.asarray(edges[::-1])


def _ward(length: np.ndarray, means: np.ndarray, limit: float) -> np.ndarray:
    """Merge segments, neighbours or not, while that costs less than ``limit``."""
    length, means = length.copy(), means.copy()
    group = np.arange(len(length))
    while len(length) > 1:
        a, b = np.triu_indices(len(length), 1)
        loss = np.mean((means[a] - means[b]) ** 2, axis=1) / (
            1 / length[a] + 1 / length[b]
        )
        best = loss.argmin()
        if loss[best] > limit:
            break
        i, j = a[best], b[best]
        length[i] += length[j]
        means[i] += (means[j] - means[i]) * length[j] / length[i]
        group[group == j] = i
        group[group > j] -= 1
        length = np.delete(length, j)
        means = np.delete(means, j, axis=0)
    return group


def split(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Boundaries, the state of each segment, and each boundary's width and strength.

    ``None`` when the channel hardly moves from row to row.
    """
    v = x[:, 0]
    sd = v.std()
    if sd < 1e-14 or np.abs(np.diff(v)).mean() < 0.04 * sd:
        return None
    z = np.pad((v - v.mean()) / sd, (64, 63), mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(z, 128)[::STEP]
    f = np.sqrt(np.abs(np.fft.rfft(patches * np.hanning(128)))[:, 1:])
    f = (f - f.mean(0)) / np.maximum(f.std(0), 0.01)
    penalty = 0.5 * float(np.log(len(f)))
    edges = _partition(f, int(np.ceil(np.sqrt(len(f)) / 2)), penalty)
    length = np.diff(edges)
    means = np.add.reduceat(f, edges[:-1], axis=0) / length[:, None]
    labels = _ward(length, means, penalty)
    width = np.minimum(length[:-1], length[1:]) * STEP
    strength = np.mean(np.diff(means, axis=0) ** 2, axis=1) / (
        (1 / length[:-1] + 1 / length[1:]) * penalty
    )
    return refine(x, edges[1:-1] * STEP, STEP), labels, width, strength
