"""What the other columns say about a missing cell, and how that is kept fresh.

The columns are modelled as jointly normal. A missing cell gets its expected
value given the cells of its own row that are there. The normal is fitted on the
warm-up with expectation maximisation (EM), which copes with gaps. After the
warm-up it is updated online: rows are read in blocks of 24, each block with the
parameters learned from the blocks before it (an online EM in the spirit of
Cappé and Moulines, 2009).

Every number for a row is the same whatever other rows are passed along with it,
to the last bit. Matrix products run on blocks of a fixed shape that are aligned
to the row number, and everything else is one LAPACK call per row or a sum along
the last axis. Cutting a series short therefore changes nothing before the cut.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

#: Rows per matrix product.
_BLOCK = 256
#: Cells per batch of stacked LAPACK calls, to bound memory.
_MAX_CELLS = 3_000_000
#: Rows between two updates of the online parameters.
_REFRESH = 24
#: Half-lives, in rows, of the fast and the slow running estimate.
_HALF_LIVES = (100.0, 1000.0)
#: A reading this many standard deviations from what the other columns imply is
#: kept, but not used to predict its neighbours.
_OUTLIER = 4.0


def rowwise_product(a: np.ndarray, b: np.ndarray, row0: int = 0) -> np.ndarray:
    """``a @ b`` where row ``i`` depends on ``a[i]``, ``b`` and ``row0 + i`` only."""
    n = len(a)
    out = np.empty((n, b.shape[1]))
    block = np.zeros((_BLOCK, a.shape[1]))
    i = 0
    while i < n:
        at = (row0 + i) % _BLOCK
        m = min(_BLOCK - at, n - i)
        block.fill(0.0)
        block[at : at + m] = a[i : i + m]
        out[i : i + m] = (block @ b)[at : at + m]
        i += m
    return out


def ridge(s: np.ndarray) -> np.ndarray:
    """``s`` made symmetric, with a millionth of its mean variance on the diagonal."""
    lift = 1e-6 * max(float(np.mean(np.diag(s))), 1e-8) + 1e-8
    s = 0.5 * (s + s.T)
    s[np.diag_indices(len(s))] += lift
    return s


@dataclass(frozen=True)
class Gaussian:
    """A multivariate normal: mean, covariance and inverse covariance."""

    mean: np.ndarray
    cov: np.ndarray
    inv: np.ndarray

    @classmethod
    def of(cls, mean: np.ndarray, cov: np.ndarray) -> Gaussian:
        inv = np.linalg.inv(cov)
        return cls(mean, cov, 0.5 * (inv + inv.T))


def _by_missing(k: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Group rows by how many cells they miss."""
    order = np.argsort(k, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(k[order])) + 1):
        if rows.size:
            yield int(k[rows[0]]), rows


def condition(
    x: np.ndarray, g: Gaussian, row0: int = 0, *, spread: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Fill each row's gaps with their expectation given the rest of the row.

    Returns the filled rows and, if ``spread``, the summed conditional covariance
    of the filled cells, which EM needs (zeros otherwise).
    """
    n, d = x.shape
    gap = np.isnan(x)
    missing = gap.sum(axis=1)
    centred = np.where(gap, 0.0, x - g.mean)
    out = np.where(gap, 0.0, x)
    total = np.zeros(d * d)
    small = (missing > 0) & (missing <= d - missing)
    scores = rowwise_product(centred, g.inv, row0) if small.any() else None
    for k, group in _by_missing(missing):
        if k == 0:
            continue
        o = d - k
        step = max(1, _MAX_CELLS // (k * max(k, o)))
        for i in range(0, group.size, step):
            rows = group[i : i + step]
            here = np.nonzero(gap[rows])[1].reshape(rows.size, k)
            cov = None
            if k <= o:  # few gaps: work with the inverse covariance
                assert scores is not None
                cov = np.linalg.inv(g.inv[here[:, :, None], here[:, None, :]])
                pull = np.take_along_axis(scores[rows], here, axis=1)
                fill = g.mean[here] - (cov * pull[:, None, :]).sum(axis=-1)
            elif o == 0:  # nothing seen in the row
                fill = np.broadcast_to(g.mean[here[0]], here.shape)
                if spread:
                    total += rows.size * g.cov.ravel()
            else:  # many gaps: work with the covariance of what is there
                seen = np.nonzero(~gap[rows])[1].reshape(rows.size, o)
                s_oo = g.cov[seen[:, :, None], seen[:, None, :]]
                s_om = g.cov[seen[:, :, None], here[:, None, :]]
                x_o = np.take_along_axis(centred[rows], seen, axis=1)
                solved = np.linalg.solve(
                    s_oo, np.concatenate([s_om, x_o[:, :, None]], axis=2)
                )[:, :, :k]
                fill = g.mean[here] + (np.swapaxes(solved, 1, 2) * x_o[:, None, :]).sum(
                    axis=-1
                )
                if spread:
                    cov = g.cov[here[:, :, None], here[:, None, :]] - np.einsum(
                        "nok,nol->nkl", s_om, solved
                    )
            part = out[rows]
            np.put_along_axis(part, here, fill, axis=1)
            out[rows] = part
            if spread and cov is not None:
                cells = (here[:, :, None] * d + here[:, None, :]).ravel()
                total += np.bincount(cells, weights=cov.ravel(), minlength=d * d)
    return out, total.reshape(d, d)


def read(x: np.ndarray, g: Gaussian, row0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fill the rows of ``x``, ignoring outliers as evidence.

    Returns the filled rows and, for every reading, how far it is from what the
    rest of its row implies (0 at a gap).
    """
    precision = np.diag(g.inv)
    seen = ~np.isnan(x)
    filled, _ = condition(x, g, row0)
    resid = rowwise_product(filled - g.mean, g.inv, row0) / precision
    odd = seen & (np.abs(resid) * np.sqrt(precision) > _OUTLIER)
    if odd.any():
        again, _ = condition(np.where(odd, np.nan, x), g, row0)
        resid = rowwise_product(again - g.mean, g.inv, row0) / precision
        resid = np.where(odd, x - again, resid)
        filled = np.where(odd, x, again)
    return filled, np.where(seen, resid, 0.0)


def _pairwise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance from the pairs of cells seen together, made valid."""
    seen = ~np.isnan(x)
    count = seen.sum(axis=0).astype(float)
    mean = np.where(seen, x, 0.0).sum(axis=0) / np.maximum(count, 1)
    centred = np.where(seen, x - mean, 0.0)
    pairs = seen.astype(float).T @ seen.astype(float)
    cov = (centred.T @ centred) / np.maximum(pairs, 1.0)
    var = np.diag(cov).copy()
    var[count < 2] = 1.0
    var = np.maximum(var, 1e-8)
    cov[pairs < 2] = 0.0
    cov[np.diag_indices_from(cov)] = var
    sd = np.sqrt(var)
    corr = cov / np.outer(sd, sd)
    w, q = np.linalg.eigh(0.5 * (corr + corr.T))
    corr = (q * np.maximum(w, 1e-3)) @ q.T
    unit = np.sqrt(np.diag(corr))
    return mean, corr / np.outer(unit, unit) * np.outer(sd, sd)


def fit(x: np.ndarray, sweeps: int = 2) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean and covariance by EM, and the number of rows with any reading."""
    x = x[np.isfinite(x).any(axis=1)]
    if not len(x):  # nothing seen yet: the standard normal
        return np.zeros(x.shape[1]), np.eye(x.shape[1]), 0
    mean, cov = _pairwise(x)
    cov = ridge(cov)
    for _ in range(sweeps):
        filled, spread = condition(x, Gaussian.of(mean, cov), spread=True)
        mean = filled.mean(axis=0)
        centred = filled - mean
        before, cov = cov, ridge((centred.T @ centred + spread) / len(x))
        if np.linalg.norm(cov - before) < 1e-4 * np.linalg.norm(before):
            break
    return mean, cov, len(x)


@dataclass
class _Running:
    """Exponentially weighted totals: weight, sum and sum of outer products."""

    decay: float
    weight: float
    first: np.ndarray
    second: np.ndarray

    def add(self, rows: np.ndarray, spread: np.ndarray, elapsed: int) -> None:
        age = self.decay**elapsed
        self.weight = age * self.weight + len(rows)
        self.first = age * self.first + rows.sum(axis=0)
        self.second = age * self.second + (rows.T @ rows + spread)

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.first / self.weight
        return mean, self.second / self.weight - np.outer(mean, mean)


def stream(
    x: np.ndarray, row0: int, g: Gaussian, rows_behind: int
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`read` for rows that arrive over time, learning as it goes.

    ``g`` was fitted on ``rows_behind`` rows. After every 24th row (counted from
    the start of the series) the parameters are refreshed from the rows read so
    far: a fast estimate, steadied by a slow one that counts as one pseudo-row
    per column.
    """
    d = x.shape[1]
    second = rows_behind * (g.cov + np.outer(g.mean, g.mean))
    fast, slow = (
        _Running(0.5 ** (1.0 / h), float(rows_behind), rows_behind * g.mean, second)
        for h in _HALF_LIVES
    )
    filled, resid = np.empty(x.shape), np.empty(x.shape)
    end = row0 + len(x)
    a = row0
    while a < end:
        b = min((a // _REFRESH + 1) * _REFRESH, end)
        part = slice(a - row0, b - row0)
        filled[part], resid[part] = read(x[part], g, a)
        block = x[part]
        block = block[np.isfinite(block).any(axis=1)]
        # A long outage teaches nothing. Stop ageing before the weights vanish.
        if b < end and (len(block) or fast.weight > 1e-6):
            rows, spread = condition(block, g, spread=True)
            fast.add(rows, spread, b - a)
            slow.add(rows, spread, b - a)
            mean, cov = fast.moments()
            w = fast.weight
            g = Gaussian.of(mean, ridge((w * cov + d * slow.moments()[1]) / (w + d)))
        a = b
    return filled, resid
