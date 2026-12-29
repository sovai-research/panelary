"""Principal components in single precision, fitted on at most 5,000 rows.

The covariance of a random sample gives a slightly wider subspace than needed.
Rotating all rows inside it (a Rayleigh-Ritz step) then finds the best directions
within that subspace, so the sample decides only where to look.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE = 5000
_BLOCK = 8192
_OFFSET_RATIO = 1e2


@dataclass(frozen=True)
class Projection:
    """``z = (x - shift) @ components - offset``, frozen at fit."""

    components: np.ndarray
    offset: np.ndarray
    shift: np.ndarray | None

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = _project(x, self.components, self.shift)
        z -= self.offset
        return z


def _project(x: np.ndarray, w: np.ndarray, shift: np.ndarray | None) -> np.ndarray:
    if shift is None:
        return x @ w
    out = np.empty((len(x), w.shape[1]), np.float32)
    for s in range(0, len(x), _BLOCK):
        out[s : s + _BLOCK] = (x[s : s + _BLOCK] - shift) @ w
    return out


def _large_offset(x: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """A rough mean, when a common offset would cost float32 its digits."""
    n = len(x)
    rows = np.arange(n) if n <= 1024 else np.sort(rng.choice(n, 1024, replace=False))
    sample = x[rows].astype(np.float64)
    mean = sample.mean(0)
    trace = float(((sample - mean) ** 2).sum() / len(sample))
    if mean @ mean > _OFFSET_RATIO * max(trace, 1e-300):
        return mean.astype(np.float32)
    return None


def _orthonormal(y: np.ndarray) -> np.ndarray:
    return np.linalg.qr(y.astype(np.float64, copy=False))[0]


def _subspace(cov: np.ndarray, width: int, rng: np.random.Generator) -> np.ndarray:
    """Four steps of subspace iteration on the covariance."""
    q = _orthonormal(rng.standard_normal((cov.shape[0], width)))
    for _ in range(4):
        y = cov @ q
        s, u = np.linalg.eigh(y.T @ y)
        # QR when the covariance has fewer directions than asked for.
        q = _orthonormal(y) if s[0] <= 1e-10 * s[-1] else y @ (u / np.sqrt(s))
    return q


def fit(x: np.ndarray, d: int, seed: int) -> tuple[np.ndarray, Projection]:
    """Project float32 ``x`` onto ``d`` centred directions, largest variance first."""
    n, width = x.shape
    d = min(d, width, n)
    rng = np.random.default_rng(seed)
    shift = _large_offset(x, np.random.default_rng(seed + 1))
    if n <= SAMPLE:
        sample = x.copy()
    else:
        sample = x[np.sort(rng.choice(n, SAMPLE, replace=False))]
    sample -= sample.mean(0, dtype=np.float64).astype(np.float32)
    cov = (sample.T @ sample).astype(np.float64) / len(sample)
    basis = _subspace(cov, min(d + max(8, d // 2), width), rng)

    w = np.ascontiguousarray(basis, dtype=np.float32)
    z = _project(x, w, shift)
    mean = z.mean(0, dtype=np.float64)
    gram = (z.T @ z).astype(np.float64) / n - np.outer(mean, mean)
    u = np.linalg.eigh(gram)[1][:, ::-1][:, :d]
    components = w.astype(np.float64) @ u
    # The largest entry of each direction is positive: signs never depend on LAPACK.
    largest = np.argmax(np.abs(components), axis=0)
    sign = np.where(components[largest, np.arange(d)] < 0, -1.0, 1.0)
    u *= sign
    components *= sign
    z = z @ u.astype(np.float32)
    offset = (mean @ u).astype(np.float32)
    z -= offset
    components = np.ascontiguousarray(components, dtype=np.float32)
    return np.ascontiguousarray(z), Projection(components, offset, shift)
