"""The forces that move points: attraction, repulsion and a density nudge.

Repulsion between all pairs is summed directly for small sets. Above that the
points are spread onto a grid with cubic B-splines and the sum becomes one
convolution, done by FFT: the particle-mesh method of physics (Essmann et al.,
1995), which FIt-SNE (Linderman et al., 2019) brought to t-SNE.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

F32 = np.float32
Force = Callable[[np.ndarray], np.ndarray]


def attraction(weights: Any, alpha: float) -> Force:
    """``sum_j w_ij (y_i - y_j) / (1 + r^2 / alpha)`` over the edges of a graph."""
    count = np.diff(weights.indptr)
    rows = np.flatnonzero(count)
    start = weights.indptr[rows]
    near, share = weights.indices, weights.data

    def pull(y: np.ndarray) -> np.ndarray:
        out = np.zeros(y.shape, F32)
        if len(rows):
            gap = [np.repeat(c, count) - c[near] for c in np.ascontiguousarray(y.T)]
            w = share / (1.0 + (gap[0] ** 2 + gap[1] ** 2) * F32(1.0 / alpha))
            for axis in (0, 1):
                out[rows, axis] = np.add.reduceat(w * gap[axis], start)
        return out

    return pull


def density_nudge(idx: np.ndarray, dist: np.ndarray, *, scale: float) -> Force:
    """A small step that makes roomy neighbourhoods roomy on the map too.

    It climbs the correlation between the log radius of each row's neighbourhood
    in the data and on the map (as densMAP does: Narayan, Berger and Cho, 2021).
    No point moves further than a tenth of its neighbourhood's radius.
    """
    near = idx[:, :10].astype(np.int64)
    n, k = near.shape
    wanted = np.log(np.mean(dist[:, :k].astype(np.float64) ** 2, axis=1) + 1e-12)
    wanted -= wanted.sum() / n
    wanted_sd = np.sqrt((wanted * wanted).sum() / n)
    rows, cols = np.repeat(np.arange(n), k), near.ravel()
    start = np.arange(0, n * k, k)

    def nudge(y: np.ndarray) -> np.ndarray:
        gap = [c[rows] - c[cols] for c in y.astype(np.float64).T]
        area = np.add.reduceat((1.0 / k) * (gap[0] ** 2 + gap[1] ** 2), start) + 1e-12
        have = np.log(area)
        have -= have.sum() / n
        sd = np.sqrt((have * have).sum() / n)
        if sd < 1e-12 or wanted_sd < 1e-12:
            return np.zeros(y.shape, F32)
        corr = (have * wanted).sum() / n / (sd * wanted_sd)
        slope = (1.0 / n) * (wanted / (sd * wanted_sd) - corr * have / (sd * sd))
        coef = 2.0 * (-0.3 * slope)[rows] * (1.0 / k)
        move = np.empty((n, 2))
        for axis in (0, 1):
            pull = coef * gap[axis]
            move[:, axis] = np.add.reduceat(pull, start) - np.bincount(cols, pull, n)
        move *= scale
        radius = np.sqrt(area)
        limit = 0.1 * np.minimum(radius, np.median(radius))
        size = np.sqrt((move * move).sum(1)) + 1e-30
        return (move * np.minimum(1.0, limit / size)[:, None]).astype(F32)

    return nudge


# ── repulsion ──────────────────────────────────────────────────────────────


def repel_exactly(
    y: np.ndarray, mass: np.ndarray, alpha: float
) -> tuple[np.ndarray, float]:
    """``sum_j m_j f(r) (y_i - y_j)`` and ``sum_ij m_i m_j w(r)`` over all pairs.

    ``w = (1 + r^2 / alpha) ** -alpha`` and ``f = w / (1 + r^2 / alpha)``.
    """
    x0, x1 = y[:, 0].copy(), y[:, 1].copy()
    force = np.empty(y.shape, F32)
    total = 0.0
    for s in range(0, len(y), 256):
        e = min(s + 256, len(y))
        d0, d1 = x0[s:e, None] - x0, x1[s:e, None] - x1
        base = (d0 * d0 + d1 * d1) * F32(1.0 / alpha) + F32(1.0)
        w = _power(base, alpha)
        w[np.arange(e - s), np.arange(s, e)] = 0.0
        total += float(mass[s:e].astype(np.float64) @ (w @ mass).astype(np.float64))
        w = w / base * mass
        force[s:e, 0] = np.einsum("ij,ij->i", w, d0)
        force[s:e, 1] = np.einsum("ij,ij->i", w, d1)
    return force, total


def _power(base: np.ndarray, alpha: float) -> np.ndarray:
    """``base ** -alpha``, by square roots for the two tails the model uses."""
    root = np.sqrt(base)
    if alpha == 1.5:
        return 1.0 / (base * root)
    if alpha == 0.75:
        return 1.0 / (root * np.sqrt(root))
    return base**-alpha


class Grid(NamedTuple):
    """A mesh over the points, with the FFT sizes its convolution needs."""

    step: float
    origin: np.ndarray
    size: tuple[int, int]  # nodes along x and y
    fft: tuple[int, int]


class Stencil(NamedTuple):
    """The 16 nodes around each point, with their weights and slopes per axis."""

    nodes: np.ndarray
    wx: np.ndarray
    wy: np.ndarray
    dx: np.ndarray
    dy: np.ndarray


def cover(y: np.ndarray, widest: float) -> Grid:
    """A grid over ``y`` with at least 64 steps, none wider than ``widest``.

    The step is rounded down to a quarter power of two, so that it, and the
    transformed kernel that depends on it, stay the same while the map grows.
    """
    extent = float(np.ptp(y, axis=0).max())
    step = min(widest, max(extent, 1e-12) / 64)
    # A few far outliers must not blow the grid up: coarser steps instead.
    step = max(step, extent / max(1536.0, 8.0 * np.sqrt(len(y))))
    step = float(2.0 ** (np.floor(np.log2(step) * 4) / 4))
    low = y.min(0)
    need = np.ceil((y.max(0) - low) / step).astype(int) + 7
    fx, fy = (_fft_size(2 * int(m) - 1) for m in need)
    return Grid(step, low - 3 * step, ((fx + 1) // 2, (fy + 1) // 2), (fx, fy))


@lru_cache(maxsize=512)
def _fft_size(n: int) -> int:
    """The smallest size from ``n`` up whose only prime factors are 2, 3 and 5."""
    while True:
        rest = n
        for p in (2, 3, 5):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return n
        n += 1


def place(y: np.ndarray, grid: Grid) -> Stencil:
    """Cubic B-spline weights of each point. Points off the grid sit on its edge."""
    (gx, gy), k = grid.size, np.arange(4, dtype=np.int32)
    parts = []
    for axis, nodes in enumerate((gx, gy)):
        at = (y[:, axis] - grid.origin[axis]) / grid.step
        at = np.clip(at, 1.0, nodes - 2.0 - 1e-6)
        first = np.floor(at) - 1
        f = at - first - 1.0
        f2, f3 = f * f, f * f * f
        w = [(1 - f) ** 3, 3 * f3 - 6 * f2 + 4, -3 * f3 + 3 * f2 + 3 * f + 1, f3]
        d = [-0.5 * (1 - f) ** 2, 1.5 * f * f - 2 * f, -1.5 * f * f + f + 0.5, 0.5 * f2]
        parts.append((first.astype(np.int64), np.stack(w, 1) / 6, np.stack(d, 1)))
    (bx, wx, dx), (by, wy, dy) = parts
    offset = (k[:, None] * gx + k).ravel()
    return Stencil((by * gx + bx)[:, None] + offset, wx, wy, dx, dy)


def spectrum(fft: tuple[int, int], step: float, alpha: float) -> np.ndarray:
    """The transformed kernel ``w``, corrected for the blur of the B-splines."""
    axes, blur = [], []
    for m in fft:
        at = np.arange(m)
        axes.append(np.where(at < (m + 1) // 2, at, at - m) * step)
        wave = np.cos(2 * np.pi * at / m)
        blur.append((1 / 6) * wave + 4 / 6 + (1 / 6) * wave)
    r2 = axes[1][:, None] ** 2 + axes[0] ** 2
    kernel = np.fft.rfft2((1.0 + r2 / alpha) ** -alpha)
    return kernel / (blur[1][:, None] ** 2 * blur[0][: fft[0] // 2 + 1] ** 2)


def potential(
    grid: Grid, at: Stencil, mass: np.ndarray | None, kernel: np.ndarray
) -> tuple[np.ndarray, float]:
    """The summed kernel at every node, and its total over the points."""
    (gx, gy), (fx, fy) = grid.size, grid.fft
    w = (at.wy[:, :, None] * at.wx[:, None, :]).ravel()
    if mass is not None:
        w = w * np.repeat(mass.astype(np.float64), 16)
    load = np.bincount(at.nodes.ravel(), w, minlength=gx * gy)
    # Rows that hold only padding are skipped on the way in and on the way out.
    wave = np.fft.fft(np.fft.rfft(load.reshape(gy, gx), n=fx, axis=1), n=fy, axis=0)
    field = np.fft.irfft(np.fft.ifft(wave * kernel, axis=0)[:gy], n=fx, axis=1)
    flat = field[:, :gx].ravel()
    return flat, float(load @ flat)


def push(grid: Grid, at: Stencil, field: np.ndarray) -> np.ndarray:
    """The repulsive force at each point: minus half the slope of the potential."""
    v = np.take(field, at.nodes).reshape(-1, 4, 4)
    along_y = np.einsum("nyx,nx->ny", v, at.wx)
    along_x = np.einsum("nyx,nx->ny", v, at.dx)
    force = np.empty((len(v), 2))
    force[:, 0] = np.einsum("ny,ny->n", along_x, at.wy) * (-0.5 / grid.step)
    force[:, 1] = np.einsum("ny,ny->n", along_y, at.dy) * (-0.5 / grid.step)
    return force


def repulsion(
    mass: np.ndarray, *, alpha: float, widest: float
) -> Callable[[np.ndarray], tuple[np.ndarray, float]]:
    """The repulsion of ``len(mass)`` points: exact up to 1,500, then on a grid."""
    if len(mass) <= 1500:
        return lambda y: repel_exactly(y, mass, alpha)
    kernel = lru_cache(maxsize=4)(spectrum)
    itself = float(mass.astype(np.float64) @ mass.astype(np.float64))

    def push_all(y: np.ndarray) -> tuple[np.ndarray, float]:
        y = y.astype(np.float64)
        grid = cover(y, widest)
        at = place(y, grid)
        field, total = potential(grid, at, mass, kernel(grid.fft, grid.step, alpha))
        return push(grid, at, field).astype(F32), total - itself

    return push_all
