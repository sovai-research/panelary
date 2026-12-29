"""Groups of series that move together.

Each series becomes one point. Its values are centred, clipped at 1.5 standard
deviations, weighted so that recent dates count more, and scaled to length one.
Two series are close when they relate in the same way to all the others, not only
to each other: the point of a series is its row of similarities to every series.

With ``Z`` the standardised series, the squared distance between two points ``x``
and ``y`` is ``(x - y)' Z'Z (x - y)``. So a group needs only one weight per date,
and new series can be placed without keeping the ones it was fitted on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from panelary._internal._deps import require
from panelary.pyra._cluster._count import cut, largest_gap, ward_tree

CLIP = 1.5
MIN_OBSERVATIONS = 3
_CHUNK = 2**20


def cube(x: np.ndarray) -> np.ndarray:
    """``x`` as float32 series by date by channel, with NaN where nothing is known."""
    if x.ndim == 2:
        x = x[:, :, None]
    if x.ndim != 3 or not all(x.shape):
        raise ValueError("Expected series by date, or series by date by channel")
    if x.shape[1] < MIN_OBSERVATIONS:
        raise ValueError(
            f"Histories need at least {MIN_OBSERVATIONS} dates, got {x.shape[1]}"
        )
    if np.isinf(x).any():
        raise ValueError("Infinite or too large values. Use NaN for a missing one.")
    return x


def recency(dates: int, half_life: float | None) -> np.ndarray | None:
    """The square root of each date's weight, or None when all count the same."""
    if half_life is None:
        half_life = max(1, dates // 4)
    if np.isinf(half_life):
        return None
    out = np.exp2(np.arange(1 - dates, 1, dtype=np.float32) / (2.0 * half_life))
    out = out.astype(np.float32, copy=False)
    if out[0] == 0:
        raise ValueError(
            f"half_life={half_life} leaves the oldest of {dates} dates without any "
            "weight. Use a longer half-life or fewer dates."
        )
    return out


def standardise(
    x: np.ndarray, decay: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """One unit vector per series, and which series have enough to go on.

    Missing values are at the series' own mean, so they add nothing. A channel
    with fewer than three values, or that never changes, does not count.
    """
    n, dates, channels = x.shape
    x = x.transpose(0, 2, 1).reshape(n * channels, dates)
    missing = np.isnan(x)
    count: int | np.ndarray = dates
    if missing.any():
        seen = ~missing
        count = seen.sum(axis=1, keepdims=True, dtype=np.float32)
        seen &= count >= MIN_OBSERVATIONS
        count = np.maximum(count, 1)
        z = np.where(seen, x, np.float32(0))
        mean = z.sum(axis=1, keepdims=True, dtype=np.float64) / count
        z -= seen * mean.astype(np.float32)
    else:
        seen = np.ones((1, 1), bool)
        z = x - x.mean(axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    limit = CLIP * np.sqrt(np.einsum("ij,ij->i", z, z)[:, None] / count)
    np.clip(z, -limit, limit, out=z)
    z -= seen * (z.sum(axis=1, keepdims=True) / count)
    _unit(z, np.sqrt(np.einsum("ij,ij->i", z, z)))
    z = z.reshape(n, channels * dates)
    ok = z.any(axis=1)
    if channels > 1:
        _unit(z, np.sqrt(np.einsum("ij,ij->i", z, z)))
    if decay is not None:
        z *= np.tile(decay, channels)
        ok &= _unit(z, np.linalg.norm(z, axis=1))
    return z, np.asarray(ok)


def _unit(z: np.ndarray, norm: np.ndarray) -> np.ndarray:
    """Scale the rows to length one in place, and say which are not zero."""
    if not np.isfinite(norm).all():
        raise ValueError("Values too large for single precision. Rescale them.")
    varies = norm > 0
    z /= np.where(varies, norm, np.float32(1))[:, None]
    return np.asarray(varies)


@dataclass(frozen=True)
class Rule:
    """The group of a standardised series: the largest of ``z @ weight + bias``."""

    weight: np.ndarray
    bias: np.ndarray

    def predict(self, z: np.ndarray) -> np.ndarray:
        out = np.empty(len(z), np.int64)
        block = max(1, min(2048, _CHUNK // len(self.bias)))
        for i in range(0, len(z), block):
            # Summed in a fixed order: a label never depends on its batch.
            score = np.einsum(
                "ij,jk->ik", z[i : i + block], self.weight, optimize=False
            )
            out[i : i + block] = (score + self.bias).argmax(axis=1)
        return out


def _centres(z: np.ndarray, label: np.ndarray, k: int) -> np.ndarray:
    n = len(z)
    if k <= 64 and n * k <= _CHUNK:
        member = np.zeros((n, k), np.float32)
        member[np.arange(n), label] = 1.0
    else:
        sp = require("scipy.sparse", extra="pyra")
        ones = np.ones(n, np.float32)
        member = sp.csr_matrix((ones, label, np.arange(n + 1)), shape=(n, k))
    centre = np.asarray(member.T @ z)
    centre /= np.bincount(label, minlength=k)[:, None]
    return centre


def _rule(z: np.ndarray, centre: np.ndarray) -> Rule:
    if len(z) * len(centre) <= _CHUNK:
        weight = z.T @ (z @ centre.T)
    else:
        weight = np.zeros_like(centre.T)
        block = max(1, _CHUNK // len(centre))
        for i in range(0, len(z), block):
            weight += z[i : i + block].T @ (z[i : i + block] @ centre.T)
    return Rule(weight, -0.5 * np.einsum("ij,ji->i", centre, weight))


def _assign(z: np.ndarray, rule: Rule) -> np.ndarray:
    out = np.empty(len(z), np.int64)
    block = max(1, _CHUNK // len(rule.bias))
    for i in range(0, len(z), block):
        out[i : i + block] = (z[i : i + block] @ rule.weight + rule.bias).argmax(axis=1)
    return out


def fit(
    z: np.ndarray, k: int | None, *, cap: int, seed: int
) -> tuple[Rule, np.ndarray, str]:
    """Ward on at most 256 of the series, then up to six rounds of k-means on all."""
    n = len(z)
    how = "given"
    asked = k is not None
    if k is None:
        k, how = min(n, cap, max(2, round(np.sqrt(n / 2)))), "size"
    if k == 1:
        label = np.zeros(n, np.int64)
    elif k == n and asked:
        label = np.arange(n)
    else:
        size = min(n, max(64, min(256, 8 * k), k))
        rows: np.ndarray = np.arange(n)
        if size < n:
            rows = np.random.default_rng(seed).choice(n, size, replace=False)
        some = z if size == n else z[rows]
        if size == k and asked:
            label = np.arange(k)
        else:
            kernel = some @ some.T
            tree = ward_tree(kernel @ kernel)
            if not asked:
                best, jump = largest_gap(tree, cap)
                if jump >= 3.0:
                    k, how = best, "gap" if best > 1 else "single"
            label = cut(tree, k)
        if size < n:
            first = label
            label = _assign(z, _rule(z, _centres(some, first, k)))
            label[rows] = first
    rule = _rule(z, _centres(z, label, k))
    for _ in range(6):
        if k in (1, n):
            break
        new = _assign(z, rule)
        if np.array_equal(label, new) or not np.bincount(new, minlength=k).all():
            break
        label = new
        rule = _rule(z, _centres(z, label, k))
    if not (np.isfinite(rule.weight).all() and np.isfinite(rule.bias).all()):
        raise ArithmeticError("The grouping rule is not finite")
    return rule, label, how
