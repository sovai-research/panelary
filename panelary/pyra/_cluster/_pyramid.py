"""The graph, shrunk step by step until its top is small enough to cut exactly.

Each step joins every node with its nearest neighbour, as in FINCH (Sarfraz,
Sharma and Stiefelhagen, 2019). The neighbours of a merged node are searched
among the nodes its members link to, not among all of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from panelary._internal._deps import require

SMALLEST_TOP = 64
_MOST_LEVELS = 12
_LONGEST_LIST = 16


@dataclass(frozen=True)
class Pyramid:
    """The levels, finest first. ``parent[l]`` maps level ``l`` to ``l + 1``."""

    parent: list[np.ndarray]
    graph: list[Any]  # the diagonal holds the weight inside each node
    mass: np.ndarray  # rows per node of the top level
    centre: np.ndarray  # mean position of each node of the top level


def membership(label: np.ndarray, groups: int) -> Any:
    sp = require("scipy.sparse", extra="pyra")
    n = len(label)
    return sp.csr_matrix(
        (np.ones(n), label, np.arange(n + 1, dtype=np.int32)), shape=(n, groups)
    )


def off_diagonal(w: Any) -> Any:
    """The links between different nodes, each row in the order it had."""
    sp = require("scipy.sparse", extra="pyra")
    rows = np.repeat(np.arange(w.shape[0]), np.diff(w.indptr))
    keep = (w.indices != rows) & (w.data != 0)
    ends = np.cumsum(np.bincount(rows[keep], minlength=w.shape[0]))
    return sp.csr_matrix((w.data[keep], w.indices[keep], np.r_[0, ends]), w.shape)


def _join_nearest(nearest: np.ndarray) -> tuple[np.ndarray, int]:
    """Components of the graph that links every node to ``nearest[node]``.

    Every component holds one cycle. Pointer doubling walks each node onto it,
    and the smallest node of the cycle names the component.
    """
    step = np.asarray(nearest, dtype=np.int64)
    rounds = max(1, int(np.ceil(np.log2(max(len(step), 2)))) + 1)
    on_cycle = step.copy()
    for _ in range(rounds):
        on_cycle = on_cycle[on_cycle]
    name = on_cycle.copy()
    for _ in range(rounds):
        name = np.minimum(name, name[step])
        step = step[step]
    uniq, label = np.unique(name[on_cycle], return_inverse=True)
    return label.astype(np.int32), len(uniq)


def _edges(a: np.ndarray, b: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Distinct undirected edges ``u < v`` between different nodes, sorted."""
    dtype = np.int32 if n <= 46340 else np.int64  # n * n - 1 fits a signed key
    key = np.minimum(a, b).astype(dtype, copy=False) * dtype(n)
    key = (key + np.maximum(a, b))[a != b]
    key.sort()
    if len(key):
        key = key[np.r_[True, key[1:] != key[:-1]]]
    u = key // n
    return u, key - u * n


def _nearest_linked(u: np.ndarray, v: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """The closest linked node of each node, itself when it has no link."""
    d = np.empty(len(u), np.float32)
    for lo in range(0, len(u), 8192):
        s = slice(lo, lo + 8192)
        delta = centre[u[s]] - centre[v[s]]
        np.square(delta, out=delta)
        np.sqrt(np.maximum(delta.sum(1), 0.0), out=d[s])
    # One integer per edge sorts by distance, then outgoing edges first, then the
    # smaller neighbour: the bits of a non-negative float32 sort like its value.
    rank = d.view(np.uint32).astype(np.uint64) << np.uint64(32)
    best = np.full(len(centre), np.iinfo(np.uint64).max, np.uint64)
    np.minimum.at(best, u, rank | v.astype(np.uint64))
    np.minimum.at(best, v, rank | np.uint64(1 << 31) | u.astype(np.uint64))
    out = (best & np.uint64(0x7FFFFFFF)).astype(np.int32)
    alone = np.flatnonzero(out == 0x7FFFFFFF)
    out[alone] = alone
    return out


def _lists(
    u: np.ndarray, v: np.ndarray, n: int, centre: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Neighbour lists by distance: where each node's list starts, and the nodes."""
    gap = np.sqrt(np.maximum(((centre[u] - centre[v]) ** 2).sum(1), 0.0))
    a, b = np.concatenate([u, v]), np.concatenate([v, u])
    d = np.concatenate([gap, gap]).astype(np.float32)
    o = np.lexsort((d, a))
    a, b = a[o], b[o]
    count = np.bincount(a, minlength=n)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    keep = np.arange(len(a)) - np.repeat(start, count) < _LONGEST_LIST
    ends = np.cumsum(np.bincount(a[keep], minlength=n))
    return np.concatenate([[0], ends]).astype(np.int64), b[keep].astype(np.int32)


def _join_seeds(
    start: np.ndarray, near: np.ndarray, n: int, reach: int, rng: np.random.Generator
) -> np.ndarray:
    """About one node in ``reach + 1`` becomes a seed, the rest join the nearest."""
    priority = rng.random(n)
    count = np.diff(start)
    rows = np.repeat(np.arange(n), count)
    close = np.arange(len(near)) - np.repeat(start[:-1], count) < reach
    beaten = np.zeros(n, bool)
    lost = priority[near[close]] > priority[rows[close]]
    np.logical_or.at(beaten, rows[close], lost)
    label = np.full(n, -1, np.int64)
    label[~beaten] = np.arange(np.count_nonzero(~beaten))
    for _ in range(8):
        edge = (label < 0)[rows] & (label[near] >= 0)
        if not edge.any():
            break
        from_ = rows[edge]
        first = np.unique(from_, return_index=True)[1]
        label[from_[first]] = label[near[edge][first]]
    left = np.flatnonzero(label < 0)
    label[left] = label.max() + 1 + np.arange(len(left))
    return np.unique(label, return_inverse=True)[1].astype(np.int32)


def build(
    z: np.ndarray, idx: np.ndarray, w: Any, *, largest: int, smallest: int, seed: int
) -> Pyramid:
    """Shrink until at most ``largest`` nodes are left, and at least ``smallest``."""
    sp = require("scipy.sparse", extra="pyra")
    rng = np.random.default_rng(seed)
    n = len(idx)
    centre = z
    mass: np.ndarray = np.ones(n, np.float32)
    parent: list[np.ndarray] = []
    graph = [w]
    u = v = np.empty(0, np.int64)
    while n > largest and len(graph) < _MOST_LEVELS:
        finest = len(graph) == 1
        first = idx[:, 0] if finest else _nearest_linked(u, v, centre)
        label, m = _join_nearest(first)
        if m < smallest:
            # One step would shrink the graph too far. Take a gentler one.
            if finest:
                start = np.arange(n + 1, dtype=np.int64) * idx.shape[1]
                near = idx.ravel()
            else:
                start, near = _lists(u, v, n, centre)
            for reach in (8, 2):
                label = _join_seeds(start, near, n, reach, rng)
                m = int(label.max()) + 1
                if m >= smallest or smallest == SMALLEST_TOP:
                    break
        if m >= n or m < smallest:
            break
        parent.append(label)
        total = np.bincount(label, weights=mass, minlength=m).astype(np.float32)
        a = sp.csr_matrix((mass, (label, np.arange(n))), shape=(m, n))
        centre = np.asarray(a @ centre, dtype=np.float32) / total[:, None]
        mass = total
        a = membership(label, m)
        graph.append((a.T @ graph[-1] @ a).tocsr())
        n = m
        if n <= largest:
            break
        if finest:
            u, v = _edges(label[:, None], label[idx], n)
        else:
            u, v = _edges(label[u], label[v], n)
    return Pyramid(parent, graph, mass.astype(np.float64), centre.astype(np.float64))


def connect(w: Any, centre: np.ndarray) -> tuple[Any, int]:
    """Bridge the separate parts of the top graph, and count them.

    Dense islands (duplicated rows, sensor batches) cut a neighbour graph into
    parts, and whole groups would be spent on a few rows. A minimum spanning tree
    over the parts joins their closest nodes, with links as weak as the weakest.
    """
    csgraph = require("scipy.sparse.csgraph", extra="pyra")
    sp = require("scipy.sparse", extra="pyra")
    parts, part = csgraph.connected_components(w, directed=False)
    if parts == 1:
        return w, 1
    sq = (centre * centre).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * centre @ centre.T, 0))
    d[part[:, None] == part[None, :]] = np.inf
    order = np.argsort(part, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(part[order])) + 1]
    gap = np.minimum.reduceat(d[order], starts, axis=0)
    gap = np.minimum.reduceat(gap[:, order], starts, axis=1)
    np.fill_diagonal(gap, 0)
    gap = np.where(np.isfinite(gap), gap + 1e-12, 0)
    tree = csgraph.minimum_spanning_tree(sp.csr_matrix(gap)).tocoo()
    off = off_diagonal(w)
    weakest = float(off.data.min()) if off.nnz else 1.0
    rows: list[int] = []
    cols: list[int] = []
    for a, b in zip(tree.row, tree.col, strict=True):
        left, right = np.flatnonzero(part == a), np.flatnonzero(part == b)
        between = d[np.ix_(left, right)]
        i, j = np.unravel_index(np.argmin(between), between.shape)
        rows += [int(left[i]), int(right[j])]
        cols += [int(right[j]), int(left[i])]
    bridge = sp.csr_matrix((np.full(len(rows), weakest), (rows, cols)), shape=w.shape)
    return (w + bridge).tocsr(), int(parts)
