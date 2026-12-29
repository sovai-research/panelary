"""Several channels that hold still and then jump, often together."""

from __future__ import annotations

import numpy as np

from panelary.pyra._change._blocks import first_seen, pick_peaks

TOLERANCE = 0.02


def _jumps(x: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boundary blocks, the height of every block's jump, and the block levels."""
    start = np.arange(0, len(x), step)
    # Take off the first row before summing, to protect large offsets.
    f = np.add.reduceat(x - x[0], start, axis=0)
    f /= np.diff(np.r_[start, len(x)])[:, None]
    f -= f.mean(0)
    f /= np.maximum(f.std(0), 1e-14)
    local = (f[1:] + f[:-1]) * 0.5
    delta = abs(np.vstack((local[1:], f[-1:])) - np.vstack((f[:1], local[:-1])))
    delta.partition(-2, axis=1)
    # Two channels count in full, one that jumps alone for a quarter.
    size = np.maximum(delta[:, -2], 0.25 * delta[:, -1])
    height = np.r_[0.0, size / max(0.05, 3 * np.median(size))]
    middle = height[1:-1]
    peaks = (middle >= height[:-2]) & (middle > height[2:]) & (middle > 1)
    radius = min(6, max(1, len(f) // 12))
    return pick_peaks(height, np.flatnonzero(peaks) + 1, radius), height, f


def _refine(
    x: np.ndarray, scale: np.ndarray, locations: np.ndarray, step: int
) -> np.ndarray:
    """Move each boundary to its exact row, channels weighted by their jump."""
    if not len(locations):
        return locations
    h = min(3 * step, np.diff(np.r_[0, locations, len(x)]).min() // 2)
    if h < 3:
        return locations
    t = np.arange(1, 2 * h)
    offset = np.arange(-h, h)
    result = locations.copy()
    batch = max(1, 262144 // (2 * h * x.shape[1]))
    for start in range(0, len(locations), batch):
        loc = locations[start : start + batch]
        window = x[loc[:, None] + offset]
        window -= window[:, :1].copy()
        window /= scale
        window -= window.mean(1, keepdims=True)
        total = np.einsum("ijk,ijk->i", window, window)
        np.cumsum(window, axis=1, out=window)
        w = window[:, :-1]
        gain = np.einsum("ijk,ijk->ij", w, w) / np.maximum(total[:, None], 1e-20)
        gain *= 2 * h / (t * (2 * h - t))
        result[start : start + batch] += np.where(
            gain.max(1) > 0.7, gain.argmax(1) + 1 - h, 0
        )
    return result


def _identify(f: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Link each segment to the closest longer one, if that is close enough."""
    start = np.r_[0, cuts]
    sizes = np.diff(np.r_[start, len(f)])
    means = np.add.reduceat(f, start, axis=0) / sizes[:, None]
    order = np.argsort(-sizes, kind="stable")
    z = means[order]
    n = len(z)
    norm = np.einsum("ij,ij->i", z, z)
    parents = np.arange(n)
    # In batches: a long recording can have many segments.
    batch = max(1, 524288 // n)
    for i in range(0, n, batch):
        ids = np.arange(i, min(i + batch, n))
        end = ids[-1] + 1
        d = z[i:end] @ z[:end].T
        d *= -2
        d += norm[:end]
        d += norm[i:end, None]
        d[np.arange(end)[None, :] >= ids[:, None]] = np.inf
        nearest = d.argmin(axis=1)
        use = d[np.arange(len(ids)), nearest] <= TOLERANCE * z.shape[1]
        parents[ids[use]] = nearest[use]
    for _ in range((n - 1).bit_length()):
        parents = parents[parents]
    group = np.empty_like(order)
    group[order] = parents
    return first_seen(group)


def split(
    x: np.ndarray, scale: np.ndarray, step: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Boundaries, the state of each segment, and each boundary's width and strength."""
    cuts, height, f = _jumps(x, step)
    width = np.full(len(cuts), 2 * step)
    return _refine(x, scale, cuts * step, step), _identify(f, cuts), width, height[cuts]
