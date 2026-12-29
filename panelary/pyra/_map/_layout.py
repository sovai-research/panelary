"""Draw the map: lay out the top of the pyramid, then refine level by level."""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary.pyra._map._forces import F32, Force, attraction, density_nudge, repulsion
from panelary.pyra._map._graph import Pyramid, lift


def draw(
    levels: Pyramid,
    weights: Any,
    fine_weights: Any,
    idx: np.ndarray,
    dist: np.ndarray,
    *,
    coarse_grids: bool,
    seed: int,
) -> np.ndarray:
    """Place the few top nodes by their distances, then work down to the rows.

    Each level starts at its parents' positions and takes a few dozen t-SNE
    steps, so the overall arrangement is settled cheaply, on few nodes.
    """
    n = len(idx)
    ones = levels.mass[0]
    y = _by_distance(levels.top.astype(np.float64), levels.mass[-1].astype(np.float64))
    nudge = density_nudge(idx, dist, scale=n)
    if not levels.parent:
        # Few rows and no pyramid: start close together and take gentler steps.
        y = (y * 0.5 * np.sqrt(n)).astype(F32)
        return _refine(y, fine_weights, ones, 100, alpha=1.5, nudge=nudge, pace=0.25)
    y = (y * 2.0 * np.sqrt(len(y))).astype(F32)
    graphs = [weights]
    for parent, mass in zip(levels.parent[:-1], levels.mass[1:-1], strict=True):
        graphs.append(lift(graphs[-1], parent, len(mass)))
    for i in reversed(range(1, len(graphs))):
        mass = levels.mass[i]
        y = _spread(y, levels.parent[i], seed=seed + i)
        widest = min(0.5 * float(np.sqrt(n / len(mass))), 2.0) if coarse_grids else 0.5
        y = _refine(y, graphs[i], mass, 60, alpha=0.75, exaggeration=2.0, widest=widest)
    y = _spread(y, levels.parent[0], seed=seed)
    return _refine(y, fine_weights, ones, 30, alpha=1.5, nudge=nudge)


def _refine(
    y: np.ndarray,
    weights: Any,
    mass: np.ndarray,
    steps: int,
    *,
    alpha: float,
    exaggeration: float = 1.0,
    widest: float = 0.5,
    pace: float = 1.0,
    nudge: Force | None = None,
) -> np.ndarray:
    """Gradient descent on the t-SNE loss, with momentum and a gain per value.

    ``exaggeration`` strengthens attraction. The kernel ``(1 + r^2 / alpha) **
    -alpha`` has a heavier tail for a smaller ``alpha`` (Kobak et al., 2019).
    A node of mass ``m`` moves as the ``m`` rows it stands for would, together.
    """
    pull = attraction(weights, alpha)
    repel = repulsion(mass, alpha=alpha, widest=widest)
    rate = pace * float(mass.sum()) / exaggeration
    share = (1.0 / mass)[:, None]
    move, gain = np.zeros_like(y), np.ones_like(y)
    for _ in range(steps):
        force, total = repel(y)
        slope = 4.0 * (exaggeration * pull(y) * share - force / total)
        step = None if nudge is None else nudge(y)
        same = np.sign(slope) == np.sign(move)
        gain = np.maximum(np.where(same, gain * 0.8, gain + 0.2), 0.01)
        move = 0.8 * move - rate * gain * slope
        y = y + move
        if step is not None:
            y -= step
        y -= (mass[:, None] * y).sum(0) / mass.sum()
    return y


def _spread(y: np.ndarray, parent: np.ndarray, *, seed: int) -> np.ndarray:
    """Children at their parent, jittered by 5% of the usual gap between parents."""
    rng = np.random.default_rng(seed)
    few = y[rng.choice(len(y), 4096, replace=False)] if len(y) > 4096 else y
    d2 = _squared_distances(few.astype(np.float64))
    np.fill_diagonal(d2, np.inf)
    gap = float(np.median(np.sqrt(d2.min(1))))
    noise = rng.standard_normal((len(parent), 2)).astype(F32)
    return y[parent] + (0.05 * gap) * noise


def _squared_distances(a: np.ndarray) -> np.ndarray:
    norm = (a * a).sum(1)
    return np.maximum(norm[:, None] + norm[None, :] - 2.0 * a @ a.T, 0.0)


def _by_distance(centre: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """The 2-D layout whose distances best match those between ``centre`` rows.

    Stress majorisation (SMACOF) from the first two principal components, where a
    pair counts by the product of its masses over its distance. Centred, with a
    root mean square radius of one.
    """
    share = mass / mass.sum()
    centred = centre - (share[:, None] * centre).sum(0)
    axes = np.linalg.eigh((centred * share[:, None]).T @ centred)[1]
    y = centred @ axes[:, ::-1][:, :2]
    m = len(centre)
    want = np.sqrt(_squared_distances(centre))
    pair = np.outer(mass, mass) * np.where(want > 0, want, 1.0) ** -1.0
    np.fill_diagonal(pair, 0.0)
    solve = np.linalg.inv(-pair + np.diag(pair.sum(1)) + 1.0 / m) - 1.0 / m
    pull = (pair * want).astype(F32)
    for _ in range(100):
        y = solve @ _towards(y.astype(F32), pull)
    y = y - (mass[:, None] * y).sum(0) / mass.sum()
    radius = np.sqrt((mass * (y**2).sum(1)).sum() / mass.sum())
    return y / (radius + 1e-12)


def _towards(y: np.ndarray, pull: np.ndarray) -> np.ndarray:
    """``sum_j pull_ij (y_i - y_j) / |y_i - y_j|``, without coincident pairs."""
    x0, x1 = y[:, 0].copy(), y[:, 1].copy()
    out = np.empty(y.shape)
    for s in range(0, len(y), 128):
        d0, d1 = x0[s : s + 128, None] - x0, x1[s : s + 128, None] - x1
        far = np.sqrt(d0 * d0 + d1 * d1)
        far[far <= 1e-12] = np.inf
        ratio = pull[s : s + 128] / far
        out[s : s + 128, 0] = np.einsum("ij,ij->i", ratio, d0)
        out[s : s + 128, 1] = np.einsum("ij,ij->i", ratio, d1)
    return out
