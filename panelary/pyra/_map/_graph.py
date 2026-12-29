"""The neighbour graph as weights, and as a pyramid of ever coarser graphs."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from panelary._internal._deps import require
from panelary.pyra._map._neighbours import nearest

F32 = np.float32
#: A level this small is laid out directly; a level is never coarsened below MIN_TOP.
MAX_TOP, MIN_TOP = 1024, 64


def _sparse() -> Any:
    return require("scipy.sparse", extra="pyra", feature="PyraMap")


# ── weights ────────────────────────────────────────────────────────────────


def density_scale(radius: np.ndarray, typical: float) -> np.ndarray:
    """How hard a row pulls: ``(radius / typical) ** -0.5``, within 1/4 and 4.

    ``radius`` is the mean distance to the row's neighbours, so rows in a dense
    region pull harder. This keeps dense and sparse regions apart on the map.
    """
    ratio = np.maximum(radius, 1e-12 * typical) / typical
    return np.clip(ratio**-0.5, 0.25, 4.0)


def typical_radius(radius: np.ndarray) -> float:
    return max(float(np.median(radius)), 1e-12)


def _unit_total(weights: Any) -> Any:
    weights.sort_indices()
    weights.data = (weights.data / weights.data.sum(dtype=np.float64)).astype(F32)
    return weights


def neighbour_weights(idx: np.ndarray, scale: np.ndarray) -> Any:
    """Symmetric weights: every neighbour counts the same, times its row's scale."""
    n, k = idx.shape
    share = (np.full((n, k), 1.0 / k, F32) * scale[:, None]).astype(F32)
    rows = np.repeat(np.arange(n), k)
    one_way = _sparse().csr_matrix((share.ravel(), (rows, idx.ravel())), shape=(n, n))
    return _unit_total((one_way + one_way.T).tocsr())


def perplexity_weights(
    idx: np.ndarray, dist: np.ndarray, perplexity: float, scale: np.ndarray
) -> Any:
    """Symmetric t-SNE weights with ``perplexity`` effective neighbours per row."""
    n, k = idx.shape
    rows = np.repeat(np.arange(n), k)
    share = _gaussian_rows(dist, perplexity).ravel()
    one_way = _sparse().csr_matrix((share, (rows, idx.ravel())), shape=(n, n))
    both = ((one_way + one_way.T.tocsr()) * F32(0.5)).tocsr()
    both.eliminate_zeros()
    both = _unit_total(both).astype(np.float64)
    ends = np.repeat(scale, np.diff(both.indptr)) + scale[both.indices]
    both.data = both.data * 0.5 * ends
    return _unit_total(both)


def _gaussian_rows(dist: np.ndarray, perplexity: float) -> np.ndarray:
    """Per row, Gaussian weights whose entropy is ``log(perplexity)``.

    Newton's method on the log of each row's precision, inside a bracket that
    every evaluation tightens. A step that leaves the bracket, or that is not
    half as long as the one before, is replaced by a bisection.
    """
    d2 = dist.astype(np.float64) ** 2
    d2 -= d2.min(axis=1, keepdims=True)
    n, k = d2.shape
    target = np.log(perplexity)
    start = d2[:, min(int(perplexity), k - 1)].copy()
    start[start <= 0] = d2[start <= 0].max(1)
    precision = np.divide(1.0, start, out=np.zeros(n), where=start > 0)
    todo = np.flatnonzero(start > 0)  # rows with equally far neighbours stay even
    low, high = np.full(n, -np.inf), np.full(n, np.inf)
    last = np.full(n, np.inf)
    open_step = np.log(4.0)
    for _ in range(200):
        if not len(todo):
            break
        d, b = d2[todo], precision[todo]
        w = np.exp(-b[:, None] * d)
        total = w.sum(1)
        wd = w * d
        mean = wd.sum(1) / total
        spread = np.einsum("ij,ij->i", wd, d) / total - mean * mean
        excess = np.log(total) + b * mean - target
        here = np.log(b)
        lo = low[todo] = np.where(excess > 0, here, low[todo])
        hi = high[todo] = np.where(excess > 0, high[todo], here)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = excess / (b * b * spread)
            ahead = here + step
            good = (ahead > lo) & (ahead < hi) & (np.abs(step) < 0.5 * last[todo])
        middle = np.where(
            np.isinf(hi),
            lo + open_step,
            np.where(np.isinf(lo), hi - open_step, 0.5 * (lo + hi)),
        )
        ahead = np.where(good, ahead, middle)
        last[todo] = np.abs(ahead - here)
        done = np.abs(excess) < 1e-5
        precision[todo] = np.where(done, b, np.exp(ahead))
        todo = todo[~done]
    w = np.exp(-precision[:, None] * d2)
    return (w / w.sum(1, keepdims=True)).astype(F32)


# ── the pyramid ────────────────────────────────────────────────────────────


class Pyramid(NamedTuple):
    """Ever coarser versions of the data. Level 0 has one node per row."""

    mass: list[np.ndarray]  #: per level, how many rows each node stands for
    parent: list[np.ndarray]  #: per level but the last, each node's node one level up
    top: np.ndarray  #: the mean row of each node of the last level


def pyramid(idx: np.ndarray, z: np.ndarray, *, seed: int) -> Pyramid:
    """Merge nearest neighbours again and again until MAX_TOP nodes are left.

    Each step joins every node to its nearest neighbour and makes one node of
    each connected group (the first-neighbour rule of FINCH: Sarfraz, Sharma and
    Stiefelhagen, 2019). When the groups are so far apart that this would leave
    fewer than MIN_TOP nodes, the step merges about eight neighbours instead.
    """
    rng = np.random.default_rng(seed)
    n, k = idx.shape
    out = Pyramid([np.ones(n, F32)], [], z)
    a, b = np.repeat(np.arange(n), k), idx.ravel()  # the graph's edges
    node, near = a, b  # each node's neighbours, nearest first
    while n > MAX_TOP:
        first = np.arange(n)
        head = np.flatnonzero(_place_in_run(node, n) == 0)
        first[node[head]] = near[head]
        group = _join(first)
        if group.max() + 1 < MIN_TOP:
            group = _merge_around_peaks(node, near, n, rng)
        mass, count = out.mass[-1], int(group.max()) + 1
        total = np.bincount(group, weights=mass, minlength=count).astype(F32)
        member = _sparse().csr_matrix((mass, (group, np.arange(n))), shape=(count, n))
        mean = np.asarray(member @ out.top) / total[:, None]
        out = Pyramid([*out.mass, total], [*out.parent, group], mean)
        n = count
        if n > MAX_TOP:
            a, b = _distinct_edges(group[a], group[b], n)
            if len(a):
                node, near = _nearest_first(a, b, mean)
            else:  # every group is an island by now: link the nearest ones
                near = nearest(mean, 15, seed=seed)[0].ravel()
                node = np.repeat(np.arange(n), 15)
                a, b = node, near
    return out


def _join(first: np.ndarray) -> np.ndarray:
    """Connected groups when each node points at one other: a label per node.

    Following the pointers leads every node onto a loop, and each group has one.
    Doubling the stride each time gets there in ``log2(n)`` passes; the smallest
    node on the loop then names the group.
    """
    passes = int(np.ceil(np.log2(max(len(first), 2)))) + 1
    end = first.copy()
    for _ in range(passes):
        end = end[end]
    name, ahead = end.copy(), first.copy()
    for _ in range(passes):
        name = np.minimum(name, name[ahead])
        ahead = ahead[ahead]
    return np.unique(name[end], return_inverse=True)[1]


def _place_in_run(node: np.ndarray, n: int) -> np.ndarray:
    """For a sorted ``node`` array: how many equal entries come before each one."""
    count = np.bincount(node, minlength=n)
    return np.arange(len(node)) - np.repeat(np.cumsum(count) - count, count)


def _distinct_edges(
    a: np.ndarray, b: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each undirected edge once, loops dropped."""
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    key = np.sort(key[a != b])
    key = key[np.concatenate([[True], key[1:] != key[:-1]])[: len(key)]]
    return key // n, key % n


def _nearest_first(
    a: np.ndarray, b: np.ndarray, centre: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Up to 16 neighbours of every node along the edges, nearest first."""
    dist = np.empty(len(a), F32)
    for s in range(0, len(a), 65536):
        gap = centre[a[s : s + 65536]] - centre[b[s : s + 65536]]
        dist[s : s + 65536] = np.sqrt((gap**2).sum(1))
    node, near = np.concatenate([a, b]), np.concatenate([b, a])
    order = np.lexsort((np.concatenate([dist, dist]), node))
    node, near = node[order], near[order]
    keep = _place_in_run(node, len(centre)) < 16
    return node[keep], near[keep]


def _merge_around_peaks(
    node: np.ndarray, near: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Groups of about nine: random peaks, and every node near one joins it."""
    height = rng.random(n)
    close = _place_in_run(node, n) < 8
    beaten = np.zeros(n, bool)
    beaten[node[close][height[near[close]] > height[node[close]]]] = True
    label = np.full(n, -1, np.int64)
    label[~beaten] = np.arange(n - beaten.sum())
    for _ in range(8):
        useful = (label[node] < 0) & (label[near] >= 0)
        if not useful.any():
            break
        joins, first = np.unique(node[useful], return_index=True)
        label[joins] = label[near[useful][first]]
    alone = np.flatnonzero(label < 0)
    label[alone] = label.max() + 1 + np.arange(len(alone))
    return np.unique(label, return_inverse=True)[1]


def lift(weights: Any, parent: np.ndarray, count: int) -> Any:
    """The weights between groups: the sum over their members, own group dropped."""
    n = len(parent)
    member = _sparse().csr_matrix(
        (np.ones(n, F32), (np.arange(n), parent)), shape=(n, count)
    )
    lifted = (member.T @ weights @ member).tocsr()
    lifted.setdiag(0)
    lifted.eliminate_zeros()
    lifted.sort_indices()
    return lifted.astype(F32)
