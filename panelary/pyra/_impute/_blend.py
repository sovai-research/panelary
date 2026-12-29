"""How the balanced preset corrects and mixes the separate guesses for a cell.

Both steps learn from gaps the model makes itself: it hides readings it does have
in the warm-up, fills them the way it will fill real ones, and compares.

The correction is a linear map per column from what is known at the gap (how old
it is, the last reading, the distances one cycle ago) to the error of the plain
fill. The mix adds a share of each other guess, and that share can only shrink as
the gap gets older. Mixing models with weights fitted on cells they did not see is
stacking (Breiman, 1996).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

#: Gaps older than this many rows are treated alike.
_OLDEST = 10_000
#: Age given to a gap in a column that has not been seen yet.
_NEVER = 10**6
#: Pseudo-cells that pull a column's weights towards those of all columns.
_POOL = 200.0
#: The ages, in rows, over which the influence of a last reading fades.
_FADES = (1.0, 4.0, 16.0)


def make_gaps(seen: np.ndarray, seed: int) -> np.ndarray:
    """Hide about a tenth of each column's readings, in runs of 8 to 40 rows."""
    n, d = seen.shape
    rng = np.random.default_rng(seed)
    hidden = np.zeros((n, d), dtype=bool)
    for j in range(d):
        goal, done = round(0.1 * int(seen[:, j].sum())), 0
        for _ in range(200):
            if done >= goal:
                break
            length = min(int(rng.integers(8, 41)), n)
            at = int(rng.integers(0, max(1, n - length)))
            if not hidden[at : at + length, j].any():
                hidden[at : at + length, j] = True
                done += int(seen[at : at + length, j].sum())
    return hidden & seen


@dataclass(frozen=True)
class Memory:
    """What is remembered of each column at the end of a stretch of rows."""

    row: np.ndarray  # number of the last row with a reading, -1 if none
    value: np.ndarray  # that reading
    level: np.ndarray  # the same without its season and mean
    resid: np.ndarray  # its distance from what its neighbours implied
    trail: np.ndarray  # the distances of the last rows, 0 at gaps

    @classmethod
    def empty(cls, d: int, lags: tuple[int, ...]) -> Memory:
        zero = np.zeros(d)
        never = np.full(d, -1, dtype=np.int64)
        return cls(never, zero, zero, zero, np.zeros((max(lags, default=0), d)))


@dataclass(frozen=True)
class Recent:
    """The same, as of every row of a stretch."""

    age: np.ndarray  # rows since the last reading
    value: np.ndarray
    level: np.ndarray
    resid: np.ndarray
    trail: np.ndarray

    @classmethod
    def track(
        cls,
        x: np.ndarray,
        level: np.ndarray,
        resid: np.ndarray,
        row0: int,
        before: Memory,
    ) -> tuple[Recent, Memory]:
        n, d = x.shape
        seen = np.isfinite(x)
        last = np.where(seen, np.arange(n)[:, None], -1)
        np.maximum.accumulate(last, axis=0, out=last)
        here = last >= 0
        pick, cols = np.maximum(last, 0), np.arange(d)

        def latest(a: np.ndarray, old: np.ndarray) -> np.ndarray:
            return np.where(here, np.where(seen, a, 0.0)[pick, cols], old)

        row = np.where(here, row0 + last, before.row)
        now = row0 + np.arange(n)[:, None]
        trail = np.vstack([before.trail, np.where(seen, resid, 0.0)])
        recent = cls(
            np.where(row >= 0, now - row, _NEVER),
            latest(x, before.value),
            latest(level, before.level),
            latest(resid, before.resid),
            trail,
        )
        if n == 0:
            return recent, before
        return recent, Memory(
            row[-1],
            recent.value[-1],
            recent.level[-1],
            recent.resid[-1],
            trail[len(trail) - len(before.trail) :],
        )


@cache
def _fading(rows: float) -> np.ndarray:
    return np.exp(-(np.arange(_OLDEST + 1) - 1.0) / rows)


def _fade(age: np.ndarray, rows: float) -> np.ndarray:
    """1 for a gap's first row, then less and less over about ``rows`` rows.

    Read from a table, so that a value cannot depend on how many are asked for:
    some processors round ``exp`` differently at the end of an array.
    """
    return _fading(rows)[np.minimum(age, _OLDEST)]


def clues(
    cells: tuple[np.ndarray, np.ndarray],
    recent: Recent,
    across: np.ndarray,
    carried: np.ndarray,
    lags: tuple[int, ...],
) -> np.ndarray:
    """The inputs of the correction at each cell ``(row, column)``.

    ``across`` is the guess from the neighbours alone and ``carried`` the plain
    fill, both without season and mean.
    """
    t, j = cells
    age, resid = recent.age[t, j], recent.resid[t, j]
    gap = across - carried
    out = [gap, gap * _fade(age, 16.0)]
    out += [resid * _fade(age, rows) for rows in (1.0, 4.0, 16.0, 64.0)]
    out.append((recent.level[t, j] - carried) * _fade(age, 4.0))
    lead = max(lags, default=0)
    out += [recent.trail[t + lead - lag, j] for lag in lags]
    return np.column_stack(out)


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(a, b)
    except np.linalg.LinAlgError:  # nothing to learn from
        return np.linalg.lstsq(a, b, rcond=None)[0]


def _columns(col: np.ndarray, d: int) -> list[np.ndarray]:
    """For every column, which cells are in it."""
    order = np.argsort(col, kind="stable")
    return np.split(order, np.searchsorted(col[order], np.arange(1, d)))


def fit_correction(x: np.ndarray, y: np.ndarray, col: np.ndarray, d: int) -> np.ndarray:
    """One robust ridge per column, pulled towards the one for all columns.

    Three rounds of reweighting (Huber) keep single large errors from steering it.
    """
    p = x.shape[1]
    groups = _columns(col, d)
    weight = np.ones(len(y))
    beta = np.zeros((d, p))
    for sweep in range(4):
        if sweep:
            error = np.abs(y - np.einsum("np,np->n", x, beta[col]))
            sd = np.array(
                [1.4826 * np.median(error[ix]) if ix.size else 1.0 for ix in groups]
            )
            limit = 1.345 * np.maximum(sd, 1e-6)[col]
            weight = np.minimum(1.0, limit / np.maximum(error, 1e-12))
        wx = x * weight[:, None]
        gram = wx.T @ x
        pull = 50.0 * np.trace(gram) / (p * max(len(y), 1))
        shared = _solve(gram + pull * np.eye(p), wx.T @ y)
        for j, ix in enumerate(groups):
            if ix.size < 5:
                beta[j] = shared
                continue
            size = float(np.einsum("np,np->p", wx[ix], x[ix]).mean())
            pull = max(_POOL * size / ix.size, 1e-8)
            beta[j] = _solve(
                wx[ix].T @ x[ix] + pull * np.eye(p), wx[ix].T @ y[ix] + pull * shared
            )
    return beta


def shares(offsets: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Each other guess's distance from the main one, times each way to fade."""
    basis = np.column_stack([np.ones(len(age))] + [_fade(age, r) for r in _FADES])
    return (offsets[:, :, None] * basis[:, None, :]).reshape(
        len(age), offsets.shape[1] * basis.shape[1]
    )


def _nonnegative(gram: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The ``w >= 0`` that minimises ``w @ gram @ w - 2 * w @ target``.

    With eight weights it is cheap to solve for every choice of weights that are
    zero and keep the best answer without a negative one.
    """
    p = len(target)
    free = (np.arange(2**p)[:, None] >> np.arange(p)) % 2 == 1
    both = free[:, :, None] & free[:, None, :]
    system = np.where(both, gram, 0.0) + np.eye(p) * ~free[:, :, None]
    w = np.linalg.solve(system, np.where(free, target, 0.0)[:, :, None])[:, :, 0]
    gain = np.where((w >= 0).all(axis=1), w @ target, -np.inf)
    return w[np.argmax(gain)]


def fit_mix(x: np.ndarray, y: np.ndarray, col: np.ndarray, d: int) -> np.ndarray:
    """Weights that are never negative, per column, pulled towards the shared ones."""
    p = x.shape[1]
    gram = x.T @ x
    pull = 1e-6 * float(np.trace(gram)) / p + 1e-12
    shared = _nonnegative(gram + pull * np.eye(p), x.T @ y)
    out = np.tile(shared, (d, 1))
    for j, ix in enumerate(_columns(col, d)):
        if ix.size < p:
            continue
        gram = x[ix].T @ x[ix]
        pull = _POOL * float(np.trace(gram)) / p / ix.size + 1e-12
        out[j] = _nonnegative(gram + pull * np.eye(p), x[ix].T @ y[ix] + pull * shared)
    return out
