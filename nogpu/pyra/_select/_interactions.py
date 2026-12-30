"""Pairs and triples of columns that matter together but not alone."""

from __future__ import annotations

import numpy as np


def _collisions(
    bits: np.ndarray,
    target: np.ndarray,
    order: int,
    rng: np.random.Generator,
    rounds: int = 16,
) -> np.ndarray:
    """Groups whose signs multiply to the target's sign, or its opposite.

    Reads each column's signs on a few random rows as a number, so that a match
    is a table lookup and not a search over all groups.
    """
    d, n = bits.shape
    if d < order or n < 4 * (2**order):
        return np.empty((0, order), int)
    if order == 3:
        u, v = np.triu_indices(min(d, 256), 1)
    else:
        u = v = np.arange(d)
    width = min(n, 30, max(8, int(np.ceil(np.log2(d * len(u) / 32)))))
    mask = np.uint32((1 << width) - 1)
    shifts = np.left_shift(np.uint32(1), np.arange(width, dtype=np.uint32))
    found = []
    for _ in range(rounds):
        rows = rng.choice(n, width, replace=False)
        code = bits[:, rows].astype(np.uint32) @ shifts
        y = target[rows].astype(np.uint32) @ shifts
        # A pattern and its opposite share one key.
        key = np.minimum(code, code ^ mask)
        if order == 3:
            ids = rng.choice(d, 256, replace=False) if d > 256 else np.arange(d)
            left, right = ids[u], ids[v]
            query = code[left] ^ code[right] ^ y
        else:
            left = right = u
            query = code ^ y
        query = np.minimum(query, query ^ mask)
        if width <= 18:
            lookup = np.full(1 << (width - 1), -1, np.int32)
            lookup[key] = np.arange(d)
            match = lookup[query]
            valid = match >= 0
        else:
            idx = np.argsort(key, kind="stable")
            pos = np.minimum(d - 1, np.searchsorted(key[idx], query))
            match = idx[pos]
            valid = key[match] == query
        hit = np.flatnonzero(valid & (left != match) & (right != match))
        if not len(hit):
            continue
        if len(hit) > 64:
            hit = rng.choice(hit, 64, replace=False)
        group = [left[hit], right[hit]] if order == 3 else [hit]
        found.append(np.sort(np.column_stack([*group, match[hit]]), axis=1))
    if not found:
        return np.empty((0, order), int)
    return np.unique(np.vstack(found), axis=0)


def _contrast(bits: np.ndarray, groups: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Variance a group explains beyond what its members explain without it."""
    order = groups.shape[1]
    n = bits.shape[1]
    size = 1 << order
    sign = np.array([(-1) ** i.bit_count() for i in range(size)], float)
    out = np.zeros(len(groups))
    chunk = max(1, 262144 // n)
    for i in range(0, len(groups), chunk):
        g = groups[i : i + chunk]
        code = np.zeros((len(g), n), np.int32)
        for j in range(order):
            code *= 2
            code += bits[g[:, j]]
        code += np.arange(len(g), dtype=np.int32)[:, None] * size
        count = np.bincount(code.ravel(), minlength=size * len(g)).reshape(-1, size)
        weights = sign / np.maximum(1, count)
        score = np.zeros(len(g))
        for response in z.T:
            sums = np.bincount(
                code.ravel(), np.tile(response, len(g)), minlength=size * len(g)
            )
            score += np.einsum("ij,ij->i", sums.reshape(-1, size), weights) ** 2
        out[i : i + len(g)] = np.where(
            count.min(1) >= 4, score / (n * abs(weights).sum(1)), 0
        )
    return out


def _shortlist(bits: np.ndarray, groups: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The eight groups whose sign product follows the target best on 256 rows."""
    if len(groups) <= 8:
        return groups
    take = np.linspace(0, len(target) - 1, min(256, len(target)), dtype=int)
    product = bits[groups[:, 0, None], take]
    for j in range(1, groups.shape[1]):
        product ^= bits[groups[:, j, None], take]
    y = target[take].astype(np.float32)
    cov = abs(product.astype(np.float32) @ (y - y.mean()))
    return np.asarray(groups[np.argsort(-cov, kind="stable")[:8]])


def find_group(
    a: np.ndarray, z: np.ndarray, order: int
) -> tuple[tuple[int, ...], float]:
    """The strongest group of up to ``order`` columns, and its gain per column.

    The gain is net of a rough charge for how many groups were in the race.
    """
    d, n = a.shape
    rng = np.random.default_rng(3289)
    bits = a > 0
    count = bits.sum(1)
    active = np.flatnonzero((count >= 8) & (count <= n - 8))
    bits = bits[active]
    best = 0.0
    group: tuple[int, ...] = ()
    if z.shape[1] <= 2:
        targets = [z[:, 0] > 0]
    else:
        # The four largest classes, each against the rest.
        label = z.argmax(1)
        labels, first, size = np.unique(label, return_counts=True, return_index=True)
        targets = [label == i for i in labels[np.lexsort((first, -size))[:4]]]
    for q in range(2, order + 1):
        if len(bits) < q:
            continue
        if q == 2 and len(bits) <= 32:
            groups = np.column_stack(np.triu_indices(len(bits), 1))
        else:
            groups = np.unique(
                np.vstack([_collisions(bits, t, q, rng) for t in targets]), axis=0
            )
        if not len(groups):
            continue
        groups = np.unique(
            np.vstack([_shortlist(bits, groups, t) for t in targets]), axis=0
        )
        gain = _contrast(bits, groups, z)
        j = gain.argmax()
        floor = (1 + np.sqrt(2 * (q * np.log(d) + np.log(20)))) ** 2 / n
        value = float((gain[j] - floor) / q)
        if value > best:
            best = value
            group = tuple(int(i) for i in active[groups[j]])
    return group, best


def hidden_pairs(a: np.ndarray, z: np.ndarray) -> np.ndarray:
    """For each column, the best sign product it forms with any other column."""
    d, n = a.shape
    signs = np.sign(a).astype(np.float32)
    signs -= signs.mean(1, keepdims=True)
    cross = np.zeros((d, d))
    for response in z.T:
        cross += ((signs * response.astype(np.float32)) @ signs.T / n) ** 2
    np.fill_diagonal(cross, 0.0)
    return np.maximum(0, np.max(cross, axis=1) - 4 * np.log(d) / n)
