"""Cut the small top graph into groups, then carry the groups down and tidy up.

The cut is a vote between two ways of merging: by modularity (Clauset, Newman and
Moore, 2004) and by average link weight under the Genie rule (Gagolewski,
Bartoszuk and Cena, 2016), which merges the smallest group first whenever group
sizes grow too unequal.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from panelary._internal._deps import require
from panelary.pyra._cluster._pyramid import Pyramid, off_diagonal

GENIE = 0.3  # the authors' default cap on the Gini index of the group sizes
SWEEPS = 10

_Merge = Callable[[np.ndarray, int, int], None]


# --- merging -----------------------------------------------------------------


def _agglomerate(
    score: np.ndarray,
    k: int,
    merge: _Merge,
    mass: np.ndarray,
    *,
    genie: float | None = None,
    peak: bool = False,
) -> np.ndarray:
    """Merge the best-scoring pair until ``k`` groups remain.

    ``score`` is dense, with ``-inf`` where a merge is not allowed. ``merge(score,
    a, b)`` writes the merged scores into row and column ``a``. With ``peak``,
    ``k`` is a cap, and merging goes on below it while the best score is positive.
    """
    m = len(score)
    score = score.copy()
    np.fill_diagonal(score, -np.inf)
    alive = np.ones(m, bool)
    label = np.arange(m)
    best, partner = score.max(1), score.argmax(1)
    left = m
    size = np.asarray(mass, np.float64).copy()
    # Gini = sum of |x_i - x_j| over pairs / ((n - 1) sum x). Sizes are counts, so
    # the pair sum can be updated per merge without rounding.
    spread = float((2 * np.arange(1, m + 1) - m - 1) @ np.sort(size))
    total = float(size.sum())
    while left > (1 if peak else k):
        a = -1
        if genie is not None and left >= 2 and spread / ((left - 1) * total) > genie:
            pool = np.where(alive & np.isfinite(best), size, np.inf)
            c = int(np.argmin(pool))
            if np.isfinite(pool[c]):
                a = c
        if a < 0:
            a = int(np.argmax(np.where(alive, best, -np.inf)))
        if peak and left <= k and best[a] <= 0:
            break
        if not np.isfinite(best[a]):
            break
        b = int(partner[a])
        if genie is not None:
            xa, xb = size[a], size[b]
            rest = alive.copy()
            rest[a] = rest[b] = False
            v = size[rest]
            spread += (
                float(np.abs(v - (xa + xb)).sum())
                - float(np.abs(v - xa).sum())
                - float(np.abs(v - xb).sum())
                - abs(xa - xb)
            )
        a, b = min(a, b), max(a, b)
        size[a] += size[b]
        merge(score, a, b)
        alive[b] = False
        score[b, :] = -np.inf
        score[:, b] = -np.inf
        score[a, ~alive] = -np.inf
        score[~alive, a] = -np.inf
        score[a, a] = -np.inf
        label[label == b] = a
        left -= 1
        stale = alive & ((partner == a) | (partner == b))
        stale[a] = True
        rows = np.flatnonzero(stale)
        best[rows] = score[rows].max(1)
        partner[rows] = score[rows].argmax(1)
        col = score[:, a]
        better = alive & (col > best)
        best[better] = col[better]
        partner[better] = a
        best[b] = -np.inf
    return fold(np.unique(label, return_inverse=True)[1], k)


def fold(label: np.ndarray, k: int) -> np.ndarray:
    """More than ``k`` groups, no link between them: add the smallest to the largest."""
    label = label.copy()
    while label.max() + 1 > k:
        count = np.bincount(label)
        small, big = int(np.argmin(count)), int(np.argmax(count))
        label[label == small] = 1 if small == big else big
        label = np.unique(label, return_inverse=True)[1]
    return label


def _absorb(w: np.ndarray, a: int, b: int) -> None:
    w[a] += w[b]
    w[:, a] = w[a]
    w[a, a] = 0
    w[b] = 0
    w[:, b] = 0


def by_average(w: np.ndarray, mass: np.ndarray, k: int) -> np.ndarray:
    """Merge the pair with the largest link weight per pair of rows, under Genie."""
    w = w.copy()
    np.fill_diagonal(w, 0)
    size = mass.astype(np.float64).copy()

    def merge(score: np.ndarray, a: int, b: int) -> None:
        _absorb(w, a, b)
        size[a] += size[b]
        row = np.where(w[a] > 0, w[a] / (size * size[a]), -np.inf)
        score[a, :] = row
        score[:, a] = row

    score = np.where(w > 0, w / np.outer(size, size), -np.inf)
    return _agglomerate(score, k, merge, mass, genie=GENIE)


def by_modularity(
    w: np.ndarray, mass: np.ndarray, k: int, *, peak: bool = False
) -> np.ndarray:
    """Merge the pair whose links most exceed what their total weights predict."""
    total = w.sum()
    degree = w.sum(1) / total
    e = w / total
    np.fill_diagonal(e, 0)

    def merge(score: np.ndarray, a: int, b: int) -> None:
        _absorb(e, a, b)
        degree[a] += degree[b]
        row = np.where(e[a] > 0, 2 * (e[a] - degree * degree[a]), -np.inf)
        score[a, :] = row
        score[:, a] = row

    score = np.where(e > 0, 2 * (e - np.outer(degree, degree)), -np.inf)
    return _agglomerate(score, k, merge, mass, peak=peak)


def by_vote(
    w: np.ndarray, mass: np.ndarray, k: int, *, peak: bool = False
) -> np.ndarray:
    """Link two nodes by how many of the two partitions put them together."""
    first = by_modularity(w, mass, k, peak=peak)
    if peak:
        k = int(first.max()) + 1
    second = by_average(w, mass, k)
    together = np.mean([p[:, None] == p[None, :] for p in (first, second)], axis=0)
    return by_average((mass[:, None] * mass[None, :]) * together, mass, k)


# --- moving rows between groups ----------------------------------------------


def _link_sums(
    w: Any, onehot: Any, label: np.ndarray, own: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each row's link weight to every group it touches. Its own goes into ``own``."""
    s = (w if len(rows) == w.shape[0] else w[rows]) @ onehot
    s.sum_duplicates()
    own[rows] = 0.0
    at = np.repeat(rows, np.diff(s.indptr))
    same = s.indices == label[at]
    own[at[same]] = s.data[same]
    return at[~same], s.indices[~same], s.data[~same]


def _winners(
    rows: np.ndarray, cols: np.ndarray, score: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The best group per row, the lowest number on a tie. A row's links are together."""
    cuts = np.r_[0, np.flatnonzero(rows[1:] != rows[:-1]) + 1]
    top = np.maximum.reduceat(score, cuts)
    tie = score == np.repeat(top, np.diff(np.r_[cuts, len(rows)]))
    last = np.iinfo(cols.dtype).max
    return rows[cuts], np.minimum.reduceat(np.where(tie, cols, last), cuts)


def _move(
    w: Any, label: np.ndarray, k: int, rng: np.random.Generator | None
) -> np.ndarray:
    """Sweeps in which rows move to a better group. No group empties.

    With ``rng``, a random half of the rows that would raise modularity moves in
    each sweep. Without it, every row follows the majority of its links.
    """
    sp = require("scipy.sparse", extra="pyra")
    n = w.shape[0]
    degree = np.asarray(w.sum(1)).ravel()
    total = float(degree.sum())
    off = off_diagonal(w)
    label = label.copy()
    onehot = sp.csr_matrix(
        (np.ones(n), label.astype(np.int32), np.arange(n + 1, dtype=np.int32)),
        shape=(n, k),
    )
    own = np.zeros(n)
    everyone = np.arange(n)
    rows, cols, vals = _link_sums(off, onehot, label, own, everyone)
    for sweep in range(SWEEPS):
        if rng is None:
            score, better = vals, vals > own[rows]
        else:
            volume = np.bincount(label, weights=degree, minlength=k)
            d = degree[rows]
            shift = volume[cols] - volume[label[rows]] + d
            score = 2 * (vals - own[rows]) / total - 2 * d * shift / total**2
            better = score > 1e-12
            better &= (rng.random(n) < 0.5)[rows]
        if not better.any():
            break
        nodes, to = _winners(rows[better], cols[better], score[better])
        move = np.zeros(n, bool)
        move[nodes] = True
        leaving = np.bincount(label[move], minlength=k)
        emptied = np.flatnonzero(leaving >= np.bincount(label, minlength=k))
        move &= ~np.isin(label, emptied)
        if not move.any():
            continue
        ok = move[nodes]
        label[nodes[ok]] = to[ok]
        if sweep + 1 == SWEEPS:
            break
        onehot.indices[:] = label
        # Only rows that moved, or are linked to one that did, need new sums.
        dirty = move.copy()
        dirty[off[move].indices] = True
        if dirty.sum() * 2 >= n:
            rows, cols, vals = _link_sums(off, onehot, label, own, everyone)
        else:
            new = _link_sums(off, onehot, label, own, np.flatnonzero(dirty))
            keep = ~dirty[rows]
            rows = np.concatenate((rows[keep], new[0]))
            cols = np.concatenate((cols[keep], new[1]))
            vals = np.concatenate((vals[keep], new[2]))
    return label


def carry_down(
    pyramid: Pyramid, label: np.ndarray, *, modularity: bool, seed: int
) -> np.ndarray:
    """Hand the top labels to the rows, moving nodes on every level on the way."""
    k = int(label.max()) + 1
    for parent, graph in zip(
        reversed(pyramid.parent), reversed(pyramid.graph[:-1]), strict=True
    ):
        rng = np.random.default_rng(seed) if modularity else None
        label = _move(graph, label[parent], k, rng)
    return label
