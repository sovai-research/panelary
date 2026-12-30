"""The nearest neighbours of every row, in NumPy alone.

:func:`nearest` sorts the rows into about ``sqrt(n)`` cells with k-means and
compares each row only with the cells its own cell mates are close to, so the
cost grows far slower than comparing all pairs. The list is nearly exact: a
true neighbour is missed when it sits in a cell that was not searched.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32


def top_k(d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` smallest entries of each row: ``(columns, values)``, ascending.

    Exact. Each row is cut into strided groups. The ``k`` groups with the
    smallest minima hold every one of the ``k`` smallest entries, and taking
    minima is much cheaper than selecting among all columns. Rows shorter than
    ``k`` are filled up with column -1 at distance infinity.
    """
    rows, width = d.shape
    if width <= k:
        cols = np.argsort(d, axis=1, kind="stable")
        vals = np.take_along_axis(d, cols, 1)
        fill = ((0, 0), (0, k - width))
        return (
            np.pad(cols, fill, constant_values=-1),
            np.pad(vals, fill, constant_values=np.inf),
        )
    size = max(2, int(np.sqrt(3.0 * width / k)))
    groups = width // size
    tail = width - size * groups
    if size < 4 or groups <= k or k * size + tail >= width // 2:
        cols = np.argpartition(d, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(d, cols, 1)
        order = np.argsort(vals, axis=1, kind="stable")
        return np.take_along_axis(cols, order, 1), np.take_along_axis(vals, order, 1)
    lowest = d[:, : size * groups].reshape(rows, size, groups).min(axis=1)
    best = np.argpartition(lowest, k - 1, axis=1)[:, :k]
    cand = (best[:, :, None] + groups * np.arange(size)).reshape(rows, k * size)
    if tail:
        rest = np.broadcast_to(np.arange(size * groups, width), (rows, tail))
        cand = np.concatenate([cand, rest], 1)
    vals = np.take_along_axis(d, cand, 1)
    # No entry above the k-th smallest group minimum can be among the k smallest.
    limit = np.take_along_axis(lowest, best, 1).max(axis=1)
    r, j = np.nonzero(vals <= limit[:, None])
    v = vals[r, j]
    order = np.lexsort((v, r))
    first = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=rows))[:-1]])
    pick = order[first[:, None] + np.arange(k)]
    return cand[r[pick], j[pick]], v[pick]


def _to_centres(z: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Squared distance of each row to each centre, less the row's own norm."""
    d = z @ np.ascontiguousarray((-2.0 * centres).T)
    d += np.einsum("ij,ij->i", centres, centres)
    return d


def _nearest_centre(z: np.ndarray, centres: np.ndarray) -> np.ndarray:
    parts = [
        _to_centres(z[s : s + 32768], centres).argmin(1)
        for s in range(0, len(z), 32768)
    ]
    return np.concatenate(parts)


def _kmeans(z: np.ndarray, count: int, *, seed: int) -> np.ndarray:
    """Six rounds of Lloyd's k-means on at most 20,000 rows: the centres."""
    rng = np.random.default_rng(seed)
    if len(z) > 20000:
        z = z[np.sort(rng.choice(len(z), 20000, replace=False))]
    centres = z[rng.choice(len(z), count, replace=False)].copy()
    for _ in range(6):
        cell = _nearest_centre(z, centres)
        size = np.bincount(cell, minlength=count).astype(F32)
        member = np.zeros((len(z), count), F32)
        member[np.arange(len(z)), cell] = 1.0
        centres = (member.T @ z) / np.maximum(size, 1)[:, None]
        empty = np.flatnonzero(size == 0)
        if len(empty):
            centres[empty] = z[rng.choice(len(z), len(empty), replace=False)]
    return centres.astype(F32)


def _search_plan(
    z: np.ndarray, centres: np.ndarray, probes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's cell, and the ``probes`` cells that each cell searches.

    Every row votes for the four other centres nearest to it; a cell searches
    itself first and then the cells its rows ask for most.
    """
    n, count = len(z), len(centres)
    cell = np.empty(n, np.int64)
    votes = np.zeros(count * count, np.int64)
    for s in range(0, n, 32768):
        d = _to_centres(z[s : s + 32768], centres)
        own = cell[s : s + 32768] = d.argmin(1)
        liked, _ = top_k(d, min(5, count))
        ballot = (own[:, None] * count + liked).ravel()
        votes += np.bincount(ballot, minlength=count * count)
    wanted = votes.reshape(count, count).astype(np.float64)
    np.fill_diagonal(wanted, np.inf)
    norm = np.einsum("ij,ij->i", centres, centres)
    apart = norm[:, None] + norm[None, :] - 2.0 * (centres @ centres.T)
    np.fill_diagonal(apart, -1.0)
    return cell, np.lexsort((apart, -wanted), axis=-1)[:, :probes]


def _distances(z: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Distance from each row to the rows ``idx`` lists for it."""
    out = np.empty(idx.shape, F32)
    for s in range(0, len(z), 16384):
        gap = z[idx[s : s + 16384]] - z[s : s + 16384, None, :]
        out[s : s + 16384] = np.sqrt(np.einsum("ijk,ijk->ij", gap, gap))
    return out


def nearest(
    z: np.ndarray, k: int, *, probes: int = 8, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """``(idx, dist)`` of the ``k`` nearest other rows of each row, ascending.

    ``z`` is float32 with more than ``k`` rows. ``probes`` is the number of cells
    each row is compared with: more finds more of the true neighbours.
    """
    n = len(z)
    count = max(1, min(round(np.sqrt(n)), n // max(2, k)))
    cell, plan = _search_plan(z, _kmeans(z, count, seed=seed), min(probes, count))
    order = np.argsort(cell, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=count))])
    z_sorted = z[order]
    norm = np.einsum("ij,ij->i", z_sorted, z_sorted)
    # [q, 1] . [-2 y, |y|^2] = |q - y|^2 - |q|^2, which ranks the same as the distance.
    left = np.concatenate([z_sorted, np.ones((n, 1), F32)], 1)
    right = np.concatenate([-2.0 * z_sorted, norm[:, None]], 1)
    found = np.empty((n, k), np.int64)
    for c in np.unique(cell):
        spans = [(start[p], start[p + 1]) for p in plan[c]]
        cand = np.concatenate([np.arange(i, j) for i, j in spans])
        other = np.concatenate([right[i:j] for i, j in spans]).T
        block = max(256, 2**26 // len(cand))  # only a huge cell needs a second block
        for a in range(start[c], start[c + 1], block):
            rows = np.arange(a, min(a + block, start[c + 1]))
            d = left[a : rows[-1] + 1] @ other
            # A cell searches itself first, so each row meets itself on a diagonal.
            d[rows - a, rows - start[c]] = np.inf
            cols, _ = top_k(d, k)
            found[rows] = cand[cols]
            short = rows[cols[:, -1] < 0]
            if len(short):  # these cells hold too few rows: search them all
                d = left[short] @ right.T
                d[np.arange(len(short)), short] = np.inf
                found[short] = top_k(d, k)[0]
    idx = np.empty((n, k), np.int32)
    idx[order] = order[found]
    dist = _distances(z, idx)
    ranked = np.argsort(dist, axis=1, kind="stable")
    return np.take_along_axis(idx, ranked, 1), np.take_along_axis(dist, ranked, 1)


def nearest_to(z: np.ndarray, new: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` rows of ``z`` nearest to each row of ``new``, by exact search.

    ``z`` holds more than ``k`` rows.

    Each new row is multiplied on its own. One product for the whole batch would
    be faster, but its rounding depends on how many rows it holds, and a row's
    answer must not depend on its company.
    """
    norm = np.einsum("ij,ij->i", z, z)
    idx = np.empty((len(new), k), np.int64)
    dist = np.empty((len(new), k), np.float64)
    for s in range(0, len(new), 256):
        part = new[s : s + 256]
        cross = np.matmul(z, part[:, :, None])[:, :, 0]
        d = np.einsum("ij,ij->i", part, part)[:, None] - 2.0 * cross + norm
        cols = np.argpartition(d, k, axis=1)[:, :k]
        vals = np.take_along_axis(d, cols, 1)
        ranked = np.argsort(vals, axis=1, kind="stable")
        idx[s : s + 256] = np.take_along_axis(cols, ranked, 1)
        dist[s : s + 256] = np.sqrt(
            np.maximum(np.take_along_axis(vals, ranked, 1), 0.0)
        )
    return idx, dist
