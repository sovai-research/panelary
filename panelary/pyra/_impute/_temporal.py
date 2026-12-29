"""What a column's own recent past says about a missing cell.

Two filters that walk forward one row at a time and carry their state from the
warm-up into the rows after it.

:class:`Carry` is one small Kalman filter per column. It follows how far the
column has lately been from what its neighbours imply, and lets that distance
fade while the gap lasts.

:class:`Joint` is one Kalman filter for all columns together. Each column decays
towards its mean at its own rate, and the columns' surprises are correlated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from panelary.pyra._impute import _gaussian
from panelary.pyra._impute._gaussian import Gaussian

_Vectors = tuple[np.ndarray, np.ndarray]
_JointState = tuple[np.ndarray, np.ndarray, np.ndarray]

#: The longer of the two lags (1 and 8 rows) that set how fast a distance fades.
_LAG = 8


@dataclass(frozen=True)
class Carry:
    """Per column: persistence, noise variance and shock variance of the distance."""

    rho: np.ndarray
    level: np.ndarray
    noise: np.ndarray
    shock: np.ndarray

    @classmethod
    def fit(cls, resid: np.ndarray, seen: np.ndarray) -> Carry:
        def autocorrelation(lag: int) -> np.ndarray:
            a, b = resid[lag:], resid[:-lag]
            both = seen[lag:] & seen[:-lag]
            top = np.where(both, a * b, 0.0).sum(axis=0)
            size = np.sqrt(
                np.where(both, a * a, 0.0).sum(axis=0)
                * np.where(both, b * b, 0.0).sum(axis=0)
            )
            return np.where(size > 0, top / np.maximum(size, 1e-300), 0.0)

        near, far = autocorrelation(1), autocorrelation(_LAG)
        var = np.where(seen, resid * resid, 0.0).sum(axis=0) / np.maximum(
            seen.sum(axis=0), 1
        )
        lasts = (near > 1e-3) & (far > 1e-6)
        ratio = np.maximum(far, 1e-6) / np.maximum(near, 1e-3)
        rho = np.clip(np.where(lasts, ratio ** (1.0 / (_LAG - 1)), 0.0), 0.0, 0.9995)
        share = np.where(lasts, np.clip(near / np.maximum(rho, 1e-6), 0.0, 1.0), 0.0)
        level = share * var
        noise = (1.0 - share) * var + 1e-9 * (var + 1e-12)
        return cls(rho, level, noise, level * (1.0 - rho**2))

    def start(self) -> _Vectors:
        """The state before the first row: distance 0, as uncertain as it gets."""
        return np.zeros(len(self.level)), self.level

    def run(
        self, resid: np.ndarray, seen: np.ndarray, state: _Vectors
    ) -> tuple[np.ndarray, _Vectors]:
        """The expected distance at every row, from the rows before it."""
        m, p = state
        out = np.empty(resid.shape)
        fade = self.rho * self.rho
        for t in range(len(resid)):
            m = self.rho * m
            p = fade * p + self.shock
            out[t] = m
            gain = p / (p + self.noise)
            m = np.where(seen[t], m + gain * (resid[t] - m), m)
            p = np.where(seen[t], (1.0 - gain) * p, p)
        return out, (m, p)


@dataclass(frozen=True)
class Joint:
    """``x[t] - mean = decay * (x[t-1] - mean) + shock``, shocks correlated."""

    first: Gaussian
    decay: np.ndarray
    inv: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, g: Gaussian) -> Joint:
        now, before = x[1:] - g.mean, x[:-1] - g.mean
        both = np.isfinite(now) & np.isfinite(before)
        top = np.where(both, now * before, 0.0).sum(axis=0)
        size = np.where(both, before * before, 0.0).sum(axis=0)
        slope = np.where(size > 1e-12, top / np.maximum(size, 1e-12), 0.0)
        decay = np.clip(slope, -0.99, 0.999)
        _, cov, _ = _gaussian.fit(now - decay * before)
        return cls(g, decay, Gaussian.of(g.mean, _gaussian.ridge(cov)).inv)

    def run(
        self, x: np.ndarray, state: _JointState | None = None
    ) -> tuple[np.ndarray, _JointState | None]:
        """Fill the rows of ``x`` in order, from ``state`` (None: a fresh start).

        The state is the last filled row, which of its cells were gaps, and the
        inverse covariance of those cells.
        """
        mean = self.first.mean
        seen = np.isfinite(x)
        out = np.where(seen, x, 0.0)
        cross = self.inv * self.decay[None, :]
        inner = self.decay[:, None] * cross
        for t in range(len(x)):
            gap, known = np.flatnonzero(~seen[t]), np.flatnonzero(seen[t])
            if state is None:
                expected, inv = mean, self.first.inv
            else:
                expected, inv = mean + self.decay * (state[0] - mean), self.inv
            if gap.size == 0:
                state = (out[t].copy(), gap, np.zeros((0, 0)))
                continue
            surprise = x[t, known] - expected[known]
            precision = inv[np.ix_(gap, gap)]
            pull = inv[np.ix_(gap, known)] @ surprise
            if state is not None and state[1].size:
                old = state[1]
                link = cross[np.ix_(gap, old)]
                solved = np.linalg.solve(
                    state[2] + inner[np.ix_(old, old)],
                    np.column_stack([cross[np.ix_(known, old)].T @ surprise, link.T]),
                )
                precision = precision - link @ solved[:, 1:]
                pull = pull - link @ solved[:, 0]
            precision = 0.5 * (precision + precision.T)
            out[t, gap] = expected[gap] - np.linalg.solve(precision, pull)
            state = (out[t].copy(), gap, precision)
        return out, state
