"""Trailing sums that come out the same however the rows are batched.

A running total would carry rounding from row to row, so the answer would depend
on where a batch starts. Here every window adds the same values in the same
order: pairs, then pairs of pairs.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator

import numpy as np


def rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Sums of ``w`` rows in a row, from blocks of 1, 2, 4, ... rows."""
    if not 1 <= w <= len(x):
        raise ValueError("Invalid window length")
    used = 0
    block = 1
    total = x
    while True:
        if w & block:
            # This block sits before the shorter ones picked so far.
            total = total[:-block] + x[used:] if used else x
            used += block
        if block * 2 > w:
            return total
        x = x[block:] + x[:-block]
        block *= 2


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    return rolling_sum(x, w) / w


def rolling_moments(x: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of each window of ``w`` rows."""
    mean = rolling_mean(x, w)
    second = rolling_mean(x * x, w)
    var = second - mean * mean
    # The subtraction loses precision in nearly constant windows: redo those.
    bad = (var < 1.0e-10 * second) & (second > 0)
    if bad.any():
        windows = np.lib.stride_tricks.sliding_window_view(x, w, axis=0)
        ii, jj = np.nonzero(bad)
        block = max(1, 524288 // w)
        for start in range(0, len(ii), block):
            s = slice(start, start + block)
            var[ii[s], jj[s]] = windows[ii[s], jj[s]].var(axis=1)
    return mean, np.sqrt(np.maximum(0, var))


def doubling_means(
    x: np.ndarray, widths: Collection[int]
) -> Iterator[tuple[int, np.ndarray]]:
    """Trailing means for ``widths``, which are powers of two above 1."""
    width = 1
    while width < max(widths):
        x = x[width:] + x[:-width]
        width *= 2
        if width in widths:
            yield width, x / width
