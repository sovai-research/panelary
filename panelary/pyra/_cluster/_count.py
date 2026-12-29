"""Ward's tree, and the number of groups when the caller gives none."""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary._internal._deps import require


def ward_tree(gram: np.ndarray) -> np.ndarray:
    """Ward's merge tree of points known by their inner products. Uses up ``gram``."""
    distance = require("scipy.spatial.distance", extra="pyra")
    hierarchy = require("scipy.cluster.hierarchy", extra="pyra")
    diagonal = gram.diagonal().copy()
    gram *= -2
    gram += diagonal[:, None]
    gram += diagonal[None, :]
    d = distance.squareform(gram, checks=False)
    np.sqrt(np.maximum(d, 0.0, out=d), out=d)
    tree: Any = hierarchy.linkage(d, method="ward")
    return np.asarray(tree)


def cut(tree: np.ndarray, k: int) -> np.ndarray:
    """Exactly ``k`` groups, also when merges tie in height."""
    hierarchy = require("scipy.cluster.hierarchy", extra="pyra")
    n = len(tree) + 1
    label = hierarchy.fcluster(tree, k, criterion="maxclust").astype(np.int64) - 1
    if np.unique(label).size == k:
        return np.asarray(label)
    root = np.arange(2 * n - 1)
    for j in range(n - k - 1, -1, -1):
        a, b = tree[j, :2].astype(int)
        root[a] = root[b] = root[n + j]
    return np.unique(root[:n], return_inverse=True)[1]


def largest_gap(tree: np.ndarray, cap: int) -> tuple[int, float]:
    """The count, 2 to ``cap``, just before the largest relative jump in height."""
    height = tree[::-1, 2]
    if height[0] == 0.0 or cap == 1:
        return 1, np.inf
    count = min(cap, len(height))
    if count == 1:
        return 2, np.inf
    ratio = height[: count - 1] / np.maximum(height[1:count], height[0] * 1e-12)
    best = int(np.argmax(ratio))
    return best + 2, float(ratio[best])


def estimate(z: np.ndarray, cap: int, seed: int) -> int:
    """The largest gap in the Ward tree of at most 256 random rows."""
    if len(z) < 2 or cap == 1:
        return 1
    if len(z) > 256:
        z = z[np.random.default_rng(seed).choice(len(z), 256, replace=False)]
    if np.all(z == z[0]):
        return 1
    if len(z) == 2:
        return 2
    z = z.astype(np.float64)
    z -= z.mean(0)
    return largest_gap(ward_tree(z @ z.T), cap)[0]
