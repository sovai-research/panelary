"""A first cut for tables with thousands of columns."""

from __future__ import annotations

import numpy as np


def _between(
    a: np.ndarray, codes: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(a)
    total = a.sum(0)
    ss = np.einsum("ij,ij->j", a, a)
    centred = ss - total * (total / n)
    if len(counts) == 2:
        one = np.einsum("i,ij->j", codes, a)
        between = (n * one - counts[1] * total) ** 2 / (
            n * float(counts[0]) * counts[1]
        )
    else:
        sums = np.zeros((len(counts), a.shape[1]))
        np.add.at(sums, codes.astype(np.intp, copy=False), a)
        diff = sums - counts[:, None] * (total / n)
        between = np.sum(diff**2 / counts[:, None], axis=0)
    return between, centred, ss


def _rescaled(a: np.ndarray) -> np.ndarray:
    peak = np.maximum(np.abs(a.min(0)), np.abs(a.max(0)))
    # Powers of two keep values apart that differ only far behind the comma.
    a = np.ldexp(a, -np.frexp(peak)[1])
    a -= a[0].copy()
    a -= a.mean(0)
    return a


def first_cut(
    x: np.ndarray, codes: np.ndarray, counts: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """The ``size`` columns whose class means differ most, and all the scores.

    The score is the share of a column's variance that lies between the classes,
    over every row. A constant column scores -1.
    """
    n, d = x.shape
    score = np.empty(d)
    block = max(1, 1048576 // n)
    for j in range(0, d, block):
        a = x[:, j : j + block]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            num, den, ss = _between(a, codes, counts)
        bad = (~np.isfinite(num) | ~np.isfinite(den)) | ((den <= 1e-8 * ss) & (ss > 0))
        tiny = ss < 1e-270
        if tiny.any():
            bad[tiny] |= (a[:, tiny] != 0).any(0)
        if bad.any():
            num[bad], den[bad], _ = _between(_rescaled(a[:, bad]), codes, counts)
        part = score[j : j + block]
        part.fill(-1)
        np.divide(num, den, out=part, where=den > 0)
    np.minimum(score, 1, out=score)
    return np.argsort(-score, kind="stable")[:size], score
