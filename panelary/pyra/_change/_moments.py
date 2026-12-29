"""Several moving channels: the best split of the block descriptions.

A penalised optimal partition of level, movement and spread. It tries every
eighth block as a boundary, then moves each boundary it keeps to the best block.
"""

from __future__ import annotations

import numpy as np

from panelary.pyra._array import prefix
from panelary.pyra._change._blocks import describe, refine, states


def _gain(
    totals: np.ndarray, begin: np.ndarray | int, end: np.ndarray | int
) -> np.ndarray:
    delta = totals[end] - totals[begin]
    return np.asarray((delta * delta).sum(axis=-1) / (totals.shape[1] * (end - begin)))


def _partition(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(f)
    h = int(np.ceil(np.sqrt(n) / 2))
    penalty = float(np.log(n))
    totals = prefix(f)
    sites = np.r_[np.arange(0, n, 8), n]
    best = np.full(len(sites), -np.inf)
    best[0] = penalty
    previous = np.zeros(len(sites), dtype=int)
    for i in range(1, len(sites)):
        end = sites[i]
        stop = (end - h) // 8 + 1
        if stop < 1:
            continue
        values = best[:stop] + _gain(totals, sites[:stop], end)
        j = values.argmax()
        previous[i] = j
        best[i] = values[j] - penalty
    path = [n]
    i = len(sites) - 1
    while i:
        i = previous[i]
        path.append(sites[i])
    edges = np.array(path[::-1], int)
    # Move each boundary once, between its settled left and unsettled right one.
    for i in range(1, len(edges) - 1):
        a, b, c = edges[i - 1 : i + 2]
        grid = np.arange(max(a + h, b - 7), min(b + 7, c - h) + 1)
        edges[i] = grid[(_gain(totals, a, grid) + _gain(totals, grid, c)).argmax()]
    size = np.diff(edges)
    means = np.diff(totals[edges], axis=0) / size[:, None]
    gap = np.diff(means, axis=0)
    strength = (gap * gap).mean(1) / ((1 / size[:-1] + 1 / size[1:]) * penalty)
    return edges[1:-1], np.minimum(size[:-1], size[1:]), strength


def split(
    x: np.ndarray, step: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Boundaries, the state of each segment, and each boundary's width and strength."""
    f = describe(x, step)
    cuts, width, strength = _partition(f)
    labels = states(f, cuts, 0.22)
    return refine(x, cuts * step, step), labels, width * step, strength
