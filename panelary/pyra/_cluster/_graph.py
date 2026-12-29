"""The nearest-neighbour graph: who is close to whom, and how strongly.

Exact search up to 20,000 rows. Above that, rows are first sorted into cells by
k-means and each row searches only the cells near its own, so a few true
neighbours can be missed. The link weights are UMAP's (McInnes, Healy and
Melville, 2018): the same total weight around every row, whatever its density.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary._internal._deps import require

EXACT_UP_TO = 20_000
CELLS_UP_TO = 50_000


# --- the k smallest values of each row ---------------------------------------


def smallest(d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Columns and values of the ``k`` smallest entries per row, ascending.

    Each row is cut into groups of columns. The ``k`` groups with the smallest
    minima hold the ``k`` smallest entries, so only those are sorted.
    """
    b, m = d.shape
    if m <= k:
        cols = np.argsort(d, axis=1, kind="stable")
        vals = np.take_along_axis(d, cols, 1)
        if m < k:
            cols = np.concatenate([cols, np.full((b, k - m), -1, cols.dtype)], 1)
            vals = np.concatenate([vals, np.full((b, k - m), np.inf, vals.dtype)], 1)
        return cols, vals
    g = max(2, int(np.sqrt(3.0 * m / max(k, 1))))
    groups = m // g
    tail = m - g * groups
    if g < 4 or groups <= k or k * g + tail >= m // 2:
        cols = np.argpartition(d, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(d, cols, 1)
        o = np.argsort(vals, axis=1, kind="stable")
        return np.take_along_axis(cols, o, 1), np.take_along_axis(vals, o, 1)
    d = np.ascontiguousarray(d)
    low = d[:, : g * groups].reshape(b, g, groups).min(axis=1)
    pick = np.argpartition(low, k - 1, axis=1)[:, :k]
    cand = (pick[:, :, None] + groups * np.arange(g)[None, None, :]).reshape(b, k * g)
    if tail:
        rest = np.broadcast_to(np.arange(g * groups, m), (b, tail))
        cand = np.concatenate([cand, rest], 1)
    near = d.ravel()[cand + (np.arange(b, dtype=np.int64) * m)[:, None]]
    bound = np.take_along_axis(low, pick, 1).max(axis=1)
    r, j = np.nonzero(near <= bound[:, None])
    v = near[r, j]
    o = np.lexsort((v, r))
    first = np.zeros(b, np.int64)
    np.cumsum(np.bincount(r, minlength=b)[:-1], out=first[1:])
    take = o[first[:, None] + np.arange(k)[None, :]]
    return cand[r[take], j[take]], v[take]


def _by_distance(
    z: np.ndarray, idx: np.ndarray, rows: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Distances recomputed from differences, free of cancellation, ascending."""
    query = z if rows is None else z[rows]
    n, k = idx.shape
    dist = np.empty((n, k), np.float32)
    for s in range(0, n, 16384):
        near = idx[s : s + 16384]
        diff = z[np.maximum(near, 0)] - query[s : s + 16384, None, :]
        d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        d[near < 0] = np.inf
        dist[s : s + 16384] = d
    o = np.argsort(dist, axis=1, kind="stable")
    idx = np.take_along_axis(idx, o, 1).astype(np.int32, copy=False)
    return np.ascontiguousarray(idx), np.take_along_axis(dist, o, 1)


# --- the searches ------------------------------------------------------------


def exact(
    z: np.ndarray, k: int, rows: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compare every row, or just ``rows``, with every other."""
    query = z if rows is None else z[rows]
    self_ = np.arange(len(z)) if rows is None else rows
    n, tile = len(query), 1024
    sq = np.einsum("ij,ij->i", z, z)
    zt = np.ascontiguousarray((-2.0 * z).T)
    idx = np.empty((n, k), np.int32)
    buf = np.empty((min(tile, n), len(z)), np.float32)
    for s in range(0, n, tile):
        e = min(s + tile, n)
        d = buf[: e - s]
        np.matmul(query[s:e], zt, out=d)
        d += sq[None, :]
        d[np.arange(e - s), self_[s:e]] = np.inf
        idx[s:e] = smallest(d, k)[0]
    return _by_distance(z, idx, rows)


def _kmeans(
    z: np.ndarray, cells: int, *, iters: int, sample: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(z)
    s = z if sample >= n else z[np.sort(rng.choice(n, sample, replace=False))]
    centre = s[rng.choice(len(s), cells, replace=False)].copy()
    for _ in range(iters):
        label = _nearest(s, centre)[0]
        count = np.bincount(label, minlength=cells).astype(np.float32)
        onehot = np.zeros((len(s), cells), np.float32)
        onehot[np.arange(len(s)), label] = 1.0
        centre = (onehot.T @ s) / np.maximum(count, 1)[:, None]
        empty = count == 0
        if empty.any():
            centre[empty] = s[rng.choice(len(s), int(empty.sum()), replace=False)]
    return centre.astype(np.float32)


def _nearest(
    z: np.ndarray, centre: np.ndarray, *, keep: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The nearest centre of each row and, with ``keep``, the scores against all."""
    cs = np.einsum("ij,ij->i", centre, centre)
    ct = np.ascontiguousarray((-2.0 * centre).T)
    label = np.empty(len(z), np.int64)
    scores = np.empty((len(z) if keep else 0, len(centre)), np.float32)
    for s in range(0, len(z), 32768):
        d = z[s : s + 32768] @ ct
        d += cs[None, :]
        label[s : s + 32768] = d.argmin(1)
        if keep:
            scores[s : s + 32768] = d
    return label, scores


def _starts(count: np.ndarray) -> np.ndarray:
    out = np.zeros(len(count) + 1, np.int64)
    np.cumsum(count, out=out[1:])
    return out


def cells(z: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """About sqrt(n) cells. Each cell searches the 32 its own rows ask for most."""
    n, d = z.shape
    c = max(1, min(round(np.sqrt(n)), n // max(2, k)))
    probes = min(32, c)
    centre = _kmeans(z, c, iters=6, sample=20_000, seed=seed)
    label, score = _nearest(z, centre, keep=True)
    order = np.argsort(label, kind="stable")
    starts = _starts(np.bincount(label, minlength=c))
    zs = z[order]
    sq = np.einsum("ij,ij->i", zs, zs)
    cs = np.einsum("ij,ij->i", centre, centre)
    between = cs[:, None] + cs[None, :] - 2.0 * (centre @ centre.T)
    np.fill_diagonal(between, -1.0)
    top = smallest(score, min(5, c))[0]
    tally = np.bincount((label[:, None] * c + top).ravel(), minlength=c * c)
    votes = tally.reshape(c, c).astype(np.float64)
    np.fill_diagonal(votes, np.inf)
    probe = np.lexsort((between, -votes), axis=-1)[:, :probes]

    near = np.full((n, k), -1, np.int64)
    # [q, 1] @ [-2y, |y|^2] is |q - y|^2 up to a constant per query.
    query = np.empty((n, d + 1), np.float32)
    query[:, :d] = zs
    query[:, d] = 1.0
    other = np.empty((n, d + 1), np.float32)
    np.multiply(zs, -2.0, out=other[:, :d])
    other[:, d] = sq
    for cell in range(c):
        a, b = starts[cell], starts[cell + 1]
        if a == b:
            continue
        spans = [(starts[p], starts[p + 1]) for p in probe[cell]]
        cand = np.concatenate([np.arange(s, e) for s, e in spans])
        dist = query[a:b] @ np.concatenate([other[s:e] for s, e in spans]).T
        own = np.arange(b - a)  # its own cell comes first
        dist[own, own] = np.inf
        cols = smallest(dist, k)[0]
        near[a:b] = np.where(cols >= 0, cand[np.maximum(cols, 0)], -1)
    idx = np.empty((n, k), np.int32)
    idx[order] = np.where(near >= 0, order[np.maximum(near, 0)], -1)
    return _by_distance(z, idx)


def _two_level_cells(z: np.ndarray, c: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """About sqrt(c) large cells, each split in proportion to its size."""
    rng = np.random.default_rng(seed)
    n = len(z)
    coarse = max(1, round(np.sqrt(c)))
    size = min(n, max(32 * coarse * 8, 4096))
    top = _nearest(z, _kmeans(z, coarse, iters=5, sample=size, seed=seed))[0]
    order = np.argsort(top, kind="stable")
    starts = _starts(np.bincount(top, minlength=coarse))
    label = np.empty(n, np.int64)
    centres: list[np.ndarray] = []
    base = 0
    for t in range(coarse):
        rows = order[starts[t] : starts[t + 1]]
        if len(rows) == 0:
            continue
        parts = max(1, min(len(rows), round(c * len(rows) / n)))
        zt = z[rows]
        if parts == 1:
            centre = zt.mean(0, keepdims=True).astype(np.float32)
            label[rows] = base
        else:
            centre = _kmeans(
                zt,
                parts,
                iters=5,
                sample=min(len(rows), 32 * parts),
                seed=int(rng.integers(2**31)),
            )
            label[rows] = base + _nearest(zt, centre)[0]
        centres.append(centre)
        base += len(centre)
    return label, np.concatenate(centres).astype(np.float32)


def small_cells(z: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cells of about 34 rows, and about 4,800 candidates for every query."""
    n, d = z.shape
    c = max(1, min(max(1, round(n / 34)), n // max(2, k)))
    label, centre = _two_level_cells(z, c, seed)
    c = len(centre)
    count = np.bincount(label, minlength=c)
    probes = max(1, min(max(2, round(4800 * c / n)), c))
    order = np.argsort(label, kind="stable")
    starts = _starts(count)
    zs = z[order]
    sq = np.einsum("ij,ij->i", zs, zs)
    cs = np.einsum("ij,ij->i", centre, centre)
    # A pool of the nearest cells, own cell first, ranked by the votes of the rows.
    width = min(c, max(probes, 2 * probes))
    between = cs[None, :] - 2.0 * (centre @ centre.T)
    between[np.arange(c), np.arange(c)] = -np.inf
    pool = smallest(between, width)[0]
    probe = pool[:, :probes]
    if width > probes:
        ballots = min(5, width)
        votes = np.zeros((c, width), np.float64)
        by_size = np.argsort(-count, kind="stable")
        batch = max(1, 4_000_000 // max(1, int(count.max()) * width))
        for a in range(0, c, batch):
            some = by_size[a : a + batch]
            rows = int(count[some].max())
            if rows == 0:
                continue
            at = starts[some][:, None] + np.arange(rows)[None, :]
            valid = np.arange(rows)[None, :] < count[some][:, None]
            score = np.matmul(
                zs[np.where(valid, at, 0)], centre[pool[some]].transpose(0, 2, 1)
            )
            score = score * -2.0 + cs[pool[some]][:, None, :]
            best = smallest(score.reshape(-1, width), ballots)[0]
            best = best.reshape(len(some), rows, ballots)
            key = (np.arange(len(some))[:, None, None] * width + best)[valid]
            tally = np.bincount(key.ravel(), minlength=len(some) * width)
            votes[some] = tally.reshape(len(some), width)
        votes[:, 0] = np.inf
        rank = np.argsort(-votes + np.arange(width)[None, :] * 1e-6, 1, kind="stable")
        probe = np.take_along_axis(pool, rank[:, :probes], 1)

    # Row n pads the blocks. Its norm is infinite, so it is never a neighbour.
    query = np.zeros((n + 1, d + 1), np.float32)
    query[:n, :d] = zs
    query[:, d] = 1.0
    other = np.zeros((n + 1, d + 1), np.float32)
    np.multiply(zs, -2.0, out=other[:n, :d])
    other[:n, d] = sq
    other[n, d] = np.inf
    near = np.full((n, k), -1, np.int64)
    sizes = count[probe]
    total = sizes.sum(1)
    by_size = np.lexsort((total, count))[::-1]
    a = 0
    while a < c:
        rows = int(count[by_size[a]])
        if rows == 0:
            break
        batch = max(1, 24_000_000 // max(1, rows * int(total[by_size[a]])))
        some = by_size[a : a + batch]
        a += len(some)
        length = int(total[some].max())
        at = starts[some][:, None] + np.arange(rows)[None, :]
        valid = np.arange(rows)[None, :] < count[some][:, None]
        at = np.where(valid, at, n)
        # The candidates of a cell: the ranges of its probed cells, end to end.
        span = sizes[some].ravel()
        before = np.zeros(len(span), np.int64)
        np.cumsum(span[:-1], out=before[1:])
        flat = np.repeat(starts[probe[some]].ravel() - before, span)
        flat = flat + np.arange(int(span.sum()))
        head = np.zeros(len(some), np.int64)
        np.cumsum(total[some][:-1], out=head[1:])
        row = np.repeat(np.arange(len(some)), total[some])
        cand = np.full((len(some), length), n, np.int64)
        cand[row, np.arange(len(flat)) - head[row]] = flat
        dist = np.matmul(query[at], other[cand].transpose(0, 2, 1))
        own = np.arange(rows)
        dist[:, own, own] = np.inf
        cols = smallest(dist.reshape(-1, length), k)[0].reshape(len(some), rows, k)
        ids = np.take_along_axis(
            np.broadcast_to(cand[:, None, :], (len(some), rows, length)), cols, 2
        )[valid]
        near[at[valid]] = np.where(ids >= n, -1, ids)
    idx = np.empty((n, k), np.int32)
    idx[order] = np.where(near >= 0, order[np.maximum(near, 0)], -1)
    return _by_distance(z, idx)


def neighbours(z: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``k`` nearest other rows of each row and their distances, ascending."""
    if len(z) <= EXACT_UP_TO:
        return exact(z, k)
    search = cells if len(z) <= CELLS_UP_TO else small_cells
    idx, dist = search(z, k, seed)
    short = np.flatnonzero(idx[:, -1] < 0)
    if len(short):
        # Cells full of repeated rows can offer too few candidates.
        idx[short], dist[short] = exact(z, k, short)
    return idx, dist


# --- the weights -------------------------------------------------------------


def _bisect(gap: np.ndarray, target: float) -> np.ndarray:
    n = len(gap)
    lo: np.ndarray = np.zeros(n)
    hi: np.ndarray = np.full(n, np.inf)
    scale: np.ndarray = np.ones(n)
    for _ in range(64):
        big = np.exp(-gap / scale[:, None]).sum(1) > target
        hi = np.where(big, scale, hi)
        lo = np.where(big, lo, scale)
        scale = np.where(np.isinf(hi), scale * 2, (lo + hi) / 2)
    return scale


def _local_scale(gap: np.ndarray, target: float) -> np.ndarray:
    """The scale at which each row's link weights sum to ``target``.

    The sum is convex and falling in 1/scale, so Newton from zero climbs to the
    root without overshoot. Rows without a root fall back to bisection.
    """
    out = np.empty(len(gap))
    root = (gap.shape[1] - (gap > 0).sum(1)) < target
    rows = np.flatnonzero(root)
    rate, d = np.zeros(len(rows)), gap[rows]
    for _ in range(40):
        e = np.exp(-d * rate[:, None])
        step = (e.sum(1) - target) / -(e * d).sum(1)
        rate = rate - step
        done = np.abs(step) <= 1e-14 * np.abs(rate)
        if done.any():
            out[rows[done]] = 1.0 / rate[done]
            rows, rate, d = rows[~done], rate[~done], d[~done]
            if not len(rows):
                break
    rest = np.r_[np.flatnonzero(~root), rows].astype(np.int64)
    if len(rest):
        out[rest] = _bisect(gap[rest], target)
    return out


def links(idx: np.ndarray, dist: np.ndarray) -> Any:
    """Symmetric sparse weights: a link holds if either end sees it (a + b - ab)."""
    sp = require("scipy.sparse", extra="pyra")
    n, k = idx.shape
    d = dist.astype(np.float64)
    gap = np.maximum(d - d[:, :1], 0.0)
    v = np.exp(-gap / _local_scale(gap, float(np.log2(k)))[:, None]).ravel()
    rows = np.repeat(np.arange(n), k)
    w = sp.csr_matrix((v, (rows, idx.ravel().astype(np.int64))), shape=(n, n))
    wt = w.T.tocsr()
    w = (w + wt - w.multiply(wt)).tocsr()
    w.eliminate_zeros()
    w.sort_indices()
    return w
