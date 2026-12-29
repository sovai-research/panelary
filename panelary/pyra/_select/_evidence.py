"""What each column says about the target on its own: straight lines and bins."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BINS = 16


@dataclass
class Evidence:
    """What is known about each column before any is chosen."""

    #: The standardised columns, one per **row** of the matrix.
    a: np.ndarray
    #: Whether the column varies at all.
    varies: np.ndarray
    #: Covariance with each response: one for numbers, one per class for classes.
    linear: np.ndarray
    #: Share of the target that a straight line explains.
    line: np.ndarray
    #: Share of the target that 16 bins explain.
    bins: np.ndarray
    #: The best product with another column, when that was looked for.
    pair: np.ndarray = field(init=False)
    #: Columns that work together, and what each member of the group brings.
    group: tuple[int, ...] = ()
    gain: float = 0.0

    def __post_init__(self) -> None:
        self.pair = np.zeros(len(self.a))

    @property
    def alone(self) -> np.ndarray:
        """The score of each column before overlap with others counts."""
        return np.asarray(0.2 * self.line + 0.8 * self.bins + self.pair)

    def row(self, j: int) -> dict[str, float]:
        return {
            "linear": float(self.line[j]),
            "bins": float(self.bins[j]),
            "pair": float(self.pair[j]),
        }


def class_codes(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classes as 0, 1, 2, ... and the number of rows in each."""
    if y.dtype.kind in "biu" and y.min() >= 0 and y.max() < 256:
        counts = np.bincount(y.astype(np.intp, copy=False))
        if counts.min() > 0:
            return y, counts
    _, ids, counts = np.unique(y, return_inverse=True, return_counts=True)
    return ids, counts


def class_weights(p: np.ndarray, balanced: bool) -> np.ndarray:
    """Weight of each class indicator. Rare classes count for more, within reason."""
    mass = p * (1.0 - p)
    w = mass ** (-0.5 if balanced else -0.25)
    w /= np.sqrt(w**2 @ mass)
    return np.asarray(w)


def _value_and_rank(count: np.ndarray) -> np.ndarray:
    """Per bin, the standardised sum of its position and its share of rows below.

    In whole numbers until the last step, so every machine gets the same answer.
    """
    n = count.sum(1, keepdims=True)
    q = np.arange(64, dtype=np.int64)[None, :]
    x = n * q - count @ q.T
    r = 2 * count.cumsum(1) - count - n
    xx = (count * x * x).sum(1, keepdims=True)
    rr = (count * r * r).sum(1, keepdims=True)
    xr = (count * x * r).sum(1, keepdims=True)
    sx = np.sqrt(np.maximum(xx, 1))
    sr = np.sqrt(np.maximum(rr, 1))
    norm = np.sqrt(n / (2 + 2 * xr / (sx * sr)))
    return np.asarray((x / sx + r / sr) * norm)


def for_classes(
    x: np.ndarray, codes: np.ndarray, p: np.ndarray, w: np.ndarray
) -> Evidence:
    """Count classes on 64 bins per column, and pool them into 16 for the score."""
    n, d = x.shape
    c = len(p)
    # A few columns at a time keeps the tables of counts small.
    chunk = max(1, 1048576 // (64 * c + n))
    a = np.empty((d, n))
    linear = np.empty((d, c))
    spread = np.empty(d)
    known = np.empty(d)
    varies = np.empty(d, bool)
    ids = codes.astype(np.int32, copy=False)
    for start in range(0, d, chunk):
        part = slice(start, start + chunk)
        t = a[part]
        rows = np.arange(len(t), dtype=np.int32)[:, None]
        np.copyto(t, x[:, part].T)
        t -= t.mean(1, keepdims=True)
        t /= np.maximum(t.std(1, keepdims=True), 1e-12)
        code = np.clip(8 * t + 32, 0, 63).astype(np.int32)
        code += 64 * rows
        flat = np.bincount((code * c + ids).ravel(), minlength=len(t) * 64 * c)
        table = flat.reshape(len(t), 64, c)
        count = table.sum(2, dtype=np.int64)
        varies[part] = (count > 0).sum(1) > 1
        level = _value_and_rank(count)
        linear[part] = np.einsum("db,dbc->dc", level, table) / n * w
        # The small nudge puts exact ties in the upper bin on every machine.
        cell = np.clip(3 * level + 8 + 1e-12, 0, BINS - 1).astype(np.int32)
        total = np.zeros((len(t), BINS, c))
        np.add.at(total, (rows, cell), table)
        size = total.sum(2)
        expected = size[:, :, None] * p
        free = (size > 0).sum(1) - 1
        diff = (total - expected) * w
        spread[part] = np.maximum(
            0, ((np.sum(diff**2, axis=2) / (size + 2)).sum(1) - free) / n
        )
        # Information about the class, with two made-up rows per bin and a rough
        # correction for how many bins there are.
        ratio = np.log((total + 2 * p) / (expected + 2 * p))
        known[part] = np.maximum(
            0, ((total * ratio).sum((1, 2)) - 0.5 * free * (c - 1)) / n
        )
        t[:] = level.ravel()[code]
    known *= spread.sum() / max(known.sum(), 1e-12)
    return Evidence(a, varies, linear, (linear**2).sum(1), known)


def for_numbers(x: np.ndarray, z: np.ndarray) -> Evidence:
    """The same for a numeric target, on 16 fixed bins per column."""
    n, d = x.shape
    xt = np.ascontiguousarray(x.T)
    a = xt - xt.mean(1, keepdims=True)
    std = a.std(1, keepdims=True)
    a /= np.maximum(std, 1e-12)
    linear = a @ z / n
    varies = (std[:, 0] > 0) & (xt.min(1) != xt.max(1))
    code = np.clip(a * 3 + 8, 0, BINS - 1).astype(np.int32)
    code += np.arange(d, dtype=np.int32)[:, None] * BINS
    counts = np.bincount(code.ravel(), minlength=d * BINS).reshape(d, BINS)
    sums = np.bincount(
        code.ravel(), weights=np.tile(z[:, 0], d), minlength=d * BINS
    ).reshape(d, BINS)
    explained = (sums * sums / (counts + 2)).sum(1) - (counts > 0).sum(1) + 1
    bins = np.maximum(0, explained / n)
    return Evidence(a, varies, linear, np.sum(linear**2, axis=1), bins)
