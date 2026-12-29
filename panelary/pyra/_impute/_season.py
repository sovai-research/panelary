"""The repeating pattern that is taken out before anything else is modelled.

Each column gets an average value per phase of the cycle (hour of the day, hour
of the week). The cycle length is chosen once, on the warm-up. After the warm-up
the averages keep moving: every 168 rows they are computed again from all rows
before that point, with recent rows counting more. So the pattern used for a row
never contains that row or a later one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Pseudo-rows that pull each phase towards the next coarser average.
_SHRINK = 5.0
#: Rows after which an old reading counts half.
_HALF_LIFE = 1000.0
#: The averages are computed again at every multiple of this many rows.
_REFRESH = 168
#: Share and largest number of warm-up rows kept apart to choose the cycle.
_HOLDOUT, _HOLDOUT_MAX = 0.2, 2000
#: A cycle must cut the squared error on those rows by this share to be used.
_MIN_GAIN = 0.01

_DECAY = 0.5 ** (1.0 / _HALF_LIFE)


def _by_phase(a: np.ndarray, row0: int, period: int) -> np.ndarray:
    """Sum the rows of ``a`` by phase ``(row0 + i) % period``."""
    lead = row0 % period
    cycles = -(-(lead + len(a)) // period)
    grid = np.zeros((cycles * period, a.shape[1]))
    grid[lead : lead + len(a)] = a
    return grid.reshape(cycles, period, a.shape[1]).sum(axis=0)


def _profile(sums: np.ndarray, counts: np.ndarray, menu: Sequence[int]) -> np.ndarray:
    """Phase averages, pulled towards those of the longest shorter cycle that fits.

    A weekly pattern leans on the daily one, and the daily one on the column mean.
    """
    period = len(sums)
    inner = max((p for p in menu if p < period and period % p == 0), default=None)
    if inner is None:
        base = sums.sum(axis=0) / np.maximum(counts.sum(axis=0), 1e-12)
    else:
        fold = (period // inner, inner, sums.shape[1])
        base = _profile(
            sums.reshape(fold).sum(axis=0), counts.reshape(fold).sum(axis=0), menu
        )[np.arange(period) % inner]
    return (sums + _SHRINK * base) / (counts + _SHRINK)


def _fit_profile(x: np.ndarray, period: int, menu: Sequence[int]) -> np.ndarray:
    seen = np.isfinite(x)
    return _profile(
        _by_phase(np.where(seen, x, 0.0), 0, period),
        _by_phase(seen.astype(float), 0, period),
        menu,
    )


def _choose(x: np.ndarray, menu: Sequence[int]) -> int | None:
    """The cycle that best predicts the last rows of the warm-up, or None."""
    n = len(x)
    split = n - int(max(1, min(n * _HOLDOUT, _HOLDOUT_MAX)))
    early, late = x[:split], x[split:]
    seen = np.isfinite(late)
    if not seen.any():
        return None

    def error(guess: np.ndarray) -> float:
        return float(np.mean((late - guess)[seen] ** 2))

    known = np.isfinite(early)
    mean = np.where(known, early, 0.0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    best, chosen = error(mean) * (1.0 - _MIN_GAIN), None
    for period in menu:
        if split < 3 * period:
            continue
        score = error(_fit_profile(early, period, menu)[np.arange(split, n) % period])
        if score < best:
            best, chosen = score, period
    return chosen


@dataclass(frozen=True)
class Season:
    """The chosen cycle and the running phase totals at the end of the warm-up."""

    start: int
    menu: tuple[int, ...]
    period: int | None
    warmup: np.ndarray
    sums: np.ndarray
    counts: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, menu: tuple[int, ...]) -> Season:
        period = _choose(x, menu)
        if period is None:
            none = np.zeros((0, x.shape[1]))
            return cls(len(x), menu, None, np.zeros(x.shape), none, none)
        pattern = _fit_profile(x, period, menu)[np.arange(len(x)) % period]
        zero = np.zeros((period, x.shape[1]))
        return cls(len(x), menu, period, pattern, *_decayed_add(zero, zero, x, 0))

    def rows(self, x: np.ndarray) -> np.ndarray:
        """The pattern for ``x``, the rows that follow the warm-up."""
        out = np.zeros(x.shape)
        if self.period is None:
            return out
        sums, counts = self.sums, self.counts
        end = self.start + len(x)
        a = self.start
        while a < end:
            b = min((a // _REFRESH + 1) * _REFRESH, end)
            pattern = _profile(sums, counts, self.menu)
            out[a - self.start : b - self.start] = pattern[
                np.arange(a, b) % self.period
            ]
            if b < end:
                part = x[a - self.start : b - self.start]
                sums, counts = _decayed_add(sums, counts, part, a)
            a = b
        return out


def _decayed_add(
    sums: np.ndarray, counts: np.ndarray, x: np.ndarray, row0: int
) -> tuple[np.ndarray, np.ndarray]:
    """Age the phase totals by ``len(x)`` rows and add ``x``, newest row first."""
    seen = np.isfinite(x)
    weight = (_DECAY ** np.arange(len(x) - 1, -1, -1, dtype=float))[:, None]
    age = _DECAY ** len(x)
    period = len(sums)
    return (
        age * sums + _by_phase(np.where(seen, x, 0.0) * weight, row0, period),
        age * counts + _by_phase(seen * weight, row0, period),
    )
