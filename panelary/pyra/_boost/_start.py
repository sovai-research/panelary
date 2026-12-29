"""The estimate the trees start from: a ridge trend, class scores or a level."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from panelary.pyra._boost._lazy import special


class Offset:
    """A ridge trend on the numeric columns, which can extrapolate.

    One eigendecomposition gives the whole penalty path. The penalty minimizes
    generalized cross-validation or, when a row has high leverage, the exact
    leave-one-out error. Missing numbers get a mean and a flag. A weak trend is
    dropped, and the start is then the mean or the class log odds.
    """

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def _design(self, x: Any) -> np.ndarray:
        a = x[self.cols].to_numpy(float)
        z = (np.where(np.isfinite(a), a, self.fill) - self.fill) / self.scale
        # Do not extrapolate a single bad unit arbitrarily far.
        z = np.clip(z, -self.limit, self.limit)
        flags = np.isnan(a[:, self.flags]).astype(float)
        design: np.ndarray = np.column_stack([z, flags]) - self.center
        return design

    def fit(self, x: Any, y: np.ndarray, kind: str, numeric: list[int]) -> Offset:
        self.kind = kind
        n = len(y)
        self.slope: np.ndarray | None = None
        self.skill = 0.0
        self.constrained = False
        self.sensitivity: float | None = None
        self.exposure: float | None = None
        self.range_change: float | None = None
        self.range_drift: float | None = None
        self.range_folds = 0
        self.penalty: float | None = None
        self.factor = 0.0
        self.base: Any = float(y.mean())
        if kind == "multiclass":
            prob = (np.bincount(y) + 0.5) / (n + len(np.unique(y)) * 0.5)
            self.base = np.log(prob)
            return self
        if kind == "binary":
            self.base = float(np.log((y.sum() + 0.5) / (n - y.sum() + 0.5)))
        if self.mode == "none" or not numeric or n < 12:
            return self
        # Bound the dense workspace for long and very wide inputs.
        if len(numeric) > min(256, 8_000_000 // n):
            return self
        self.cols = numeric
        a = x[numeric].to_numpy(float)
        self.flags = np.flatnonzero(np.isnan(a).any(0))
        count = np.maximum(1, np.isfinite(a).sum(0))
        self.fill = np.nansum(a, 0) / count
        scale = np.sqrt(np.nansum((a - self.fill) ** 2, 0) / count)
        self.scale = np.where(scale > 0, scale, 1.0)
        # Preserve the entire training support. A fixed cap destroys additive
        # identities when rare high-value observations matter.
        filled = np.where(np.isfinite(a), a, self.fill)
        observed = np.abs((filled - self.fill) / self.scale)
        self.limit = np.maximum(12.0, 1.5 * observed.max(0))
        self.center: Any = 0
        self.center = self._design(x).mean(0)
        z = self._design(x)
        r = y.astype(float) - y.mean()
        ss = float(r @ r)
        if ss <= 0:
            return self
        # For a penalty lambda the hat matrix has eigenvalues d / (d + lambda),
        # so one set of projections serves the full path.
        gram = z.T @ z
        d, v = np.linalg.eigh(gram)
        d = np.maximum(0, d)
        xy = z.T @ r
        proj = v.T @ xy
        ridge = n * np.logspace(-5, 2, 22)
        inv = 1 / (d[:, None] + ridge)
        df = (d[:, None] * inv).sum(0)
        rss = ss - (proj**2) @ (inv * (2 - d[:, None] * inv))
        gcv = np.maximum(0, rss / ss) / np.maximum(1e-6, 1 - df / (n - 1)) ** 2
        if kind == "regression" and np.max(self.limit) > 18:
            # With a high-leverage row the average leverage misleads. Use the
            # actual ridge hat diagonal, in blocks.
            ridge = n * np.logspace(-9, 2, 24)
            inv = 1 / (d[:, None] + ridge)
            press = np.zeros(len(ridge))
            for start in range(0, n, 2048):
                b = z[start : start + 2048] @ v
                leverage = (b * b) @ inv + 1 / n
                err = r[start : start + len(b), None] - b @ (proj[:, None] * inv)
                press += ((err / np.maximum(1.0e-7, 1 - leverage)) ** 2).sum(0)
            gcv = press / ss
        j = int(np.argmin(gcv))
        if self.mode in ("stable", "guarded") and kind == "regression":
            # A strongly collinear design can hide large opposing coefficients.
            # Independent unit-variance perturbations of the design would give a
            # prediction variance of ||beta||^2. Limit this to the target variance.
            # v is orthonormal, so every norm comes from the same ridge path.
            relative = ((proj[:, None] * inv) ** 2).sum(0) / (ss / n)
            self.sensitivity = float(np.sqrt(relative[j]))
            # Strongly supported contrasts may be real. In guarded mode require
            # both an active start and a high residual-scaled risk.
            self.exposure = float(self.sensitivity * np.sqrt(max(0.0, gcv[j])))
            intervene = (
                relative[j] > 1
                if self.mode == "stable"
                else gcv[j] < 0.5 and self.exposure > 1
            )
            if intervene:
                self.constrained = True
                feasible = np.flatnonzero(relative <= 1)
                if not len(feasible):
                    return self
                j = int(feasible[np.argmin(gcv[feasible])])
        self.skill = float(1 - gcv[j])
        # Under a weak regression signal a dense extrapolator can chase spurious
        # slopes. Leave those tasks to the trees.
        if self.skill <= (0.5 if kind == "regression" else 0.0):
            return self
        self.penalty = float(ridge[j])
        beta = v @ (proj * inv[:, j])
        if (
            self.mode == "range"
            and kind == "regression"
            and x.shape[1] <= 48
            and max(48, 8 * x.shape[1]) <= n <= 4096
        ):
            self.range_change, self.range_folds = slope_drift(
                z, r, gram, xy, beta, len(numeric), self.penalty
            )
            if self.range_change is not None:
                # A nearly exact fit can have an arbitrarily small residual.
                # Require a material change on the target scale as well.
                self.range_drift = float(self.range_change / np.sqrt(max(1e-8, gcv[j])))
                if self.range_drift > 2 and self.range_change > 0.25:
                    self.constrained = True
                    return self
        # Ramp down the offset when the estimated signal is weak.
        self.factor = float(min(1, np.sqrt(self.skill / 0.55)))
        if kind == "binary":
            self._calibrate(y, z, r, v, beta, inv[:, j])
        self.slope = self.factor * beta
        return self

    def _calibrate(
        self,
        y: np.ndarray,
        z: np.ndarray,
        r: np.ndarray,
        v: np.ndarray,
        beta: np.ndarray,
        inv: np.ndarray,
    ) -> None:
        """Turn the least-squares score into log odds on row-deleted scores."""
        n = len(y)
        q = np.empty(n)
        for start in range(0, n, 2048):
            block = z[start : start + 2048]
            h = 1 / n + ((block @ v) ** 2) @ inv
            sl = slice(start, start + len(block))
            q[sl] = (block @ beta - h * r[sl]) / np.maximum(1 - h, 1e-7)
        # Penalize movement away from the smoothed intercept and zero slope.
        # Centered least-squares scores need not be centered logits.
        design = np.column_stack([np.ones(n), q])
        coefficients: np.ndarray = np.zeros(2)
        precision = np.diag([2.0, 0.25])
        for _ in range(10):
            p = special.expit(self.base + design @ coefficients)
            gradient = design.T @ (y - p) - precision @ coefficients
            hessian = design.T @ (design * (p * (1 - p))[:, None]) + precision
            step = np.linalg.solve(hessian, gradient)
            coefficients = np.clip(coefficients + step, [-2, 0], [2, 12])
            if np.max(np.abs(step)) < 1e-7:
                break
        shift, slope = coefficients
        self.base += float(self.factor * shift)
        self.factor *= slope

    def predict(self, x: Any, *, training: bool = False) -> np.ndarray:
        if self.slope is None:
            return np.broadcast_to(self.base, (len(x),) + np.shape(self.base)).copy()
        a = self._design(x)
        if training:
            # Training is one fixed batch. Preserve its reduction order, because
            # rounding a gradient can change a split tie.
            correction = np.einsum("ij,j->i", a, self.slope)
        else:
            # Prediction can receive any partition of the same rows.
            a = np.ascontiguousarray(a)
            a *= self.slope
            correction = a.sum(axis=1)
        result: np.ndarray = self.base + correction
        return np.clip(result, -8, 8) if self.kind == "binary" else result


def boundaries(z: np.ndarray, importance: np.ndarray) -> Iterator[np.ndarray]:
    """Masks for the low and the high tail of up to four influential columns."""
    n = len(z)
    k = n // 5
    for j in np.argsort(-importance, kind="stable")[:4]:
        x = z[:, j]
        low, high = np.partition(x, [k, n - k - 1])[[k, n - k - 1]]
        for strict, inclusive in ((x < low, x <= low), (x > high, x >= high)):
            # Retain whole ties. Use the tail nearest one fifth, smaller on a tie.
            a, b = np.count_nonzero(strict), np.count_nonzero(inclusive)
            test, size = (strict, a) if abs(k - a) <= abs(k - b) else (inclusive, b)
            if 0.08 * n <= size <= 0.35 * n:
                yield test


def slope_drift(
    z: np.ndarray,
    r: np.ndarray,
    gram: np.ndarray,
    xy: np.ndarray,
    beta: np.ndarray,
    width: int,
    penalty: float,
) -> tuple[float | None, int]:
    """The largest change in slope, in target SDs, when a feature range is deleted.

    Keep the basis and the per-row penalty fixed. Subtract only the holdout rows'
    moments and center the remainder to refit an unpenalized intercept. Missing
    indicators enter the solve but do not define the holdout blocks.
    """
    n, p = z.shape
    sx, sy = z.sum(axis=0), r.sum()
    importance = np.maximum(np.abs(beta[:width]), np.abs(xy[:width]) / n)
    count, largest = 0, 0.0
    for mask in boundaries(z, importance):
        a, b = z[mask], r[mask]
        m = n - len(a)
        tx, ty = sx - a.sum(axis=0), sy - b.sum()
        cov = gram - a.T @ a - np.outer(tx, tx) / m
        cov.flat[:: p + 1] += penalty * (m / n)
        target = xy - a.T @ b - tx * (ty / m)
        difference = np.linalg.solve(cov, target) - beta
        largest = max(largest, float(difference @ difference))
        count += 1
    if not count:
        return None, 0
    return float(np.sqrt(largest) / r.std()), count


class Relative:
    """Predict a scaled change from a column that already tracks the target."""

    def fit(self, x: Any, y: np.ndarray, numeric: list[int]) -> Relative | None:
        if not 2 <= len(numeric) <= 64 or len(y) < 80 or np.ptp(y) == 0:
            return None
        a = x[numeric].to_numpy(float)
        err = a - y[:, None]
        mse = np.mean(err**2, axis=0)
        indices = np.flatnonzero(mse < 0.4 * np.var(y))
        if len(indices) < 2:
            return None
        self.neighbors = [numeric[i] for i in indices]
        # Prefer a typical small departure even when a few series are huge.
        score = np.abs(err[:, indices]).mean(axis=0)
        self.reference = self.neighbors[int(np.argmin(score))]
        levels = np.abs(a[:, indices]).mean(axis=1)
        self.floor = float(np.median(levels)) * 0.25
        if self.floor <= 0 or np.quantile(levels, 0.9) < 2 * np.quantile(levels, 0.1):
            return None
        # Estimate how change magnitude grows with the local level. Shrink the
        # scale exponent halfway toward the raw units used by the loss.
        self.fallback = float(np.median(x[self.reference]))
        delta = np.abs(y - x[self.reference].to_numpy(float))
        cuts = np.quantile(levels, [0.25, 0.75])
        low, high = levels <= cuts[0], levels >= cuts[1]
        diff = np.mean(delta[low]), np.mean(delta[high])
        span = np.mean(levels[low]), np.mean(levels[high])
        self.exponent = 0.0
        if min(*diff, *span) > 0 and span[1] > 1.2 * span[0]:
            slope = np.log(diff[1] / diff[0]) / np.log(span[1] / span[0])
            self.exponent = float(np.clip(slope, 0, 1) / 2)
        return self

    def transform(self, x: Any) -> tuple[Any, np.ndarray, np.ndarray]:
        level = x[self.reference].fillna(self.fallback).to_numpy(float)
        neighbors = x[self.neighbors].to_numpy(float)
        a = np.where(np.isnan(neighbors), level[:, None], neighbors)
        location = 4 * self.floor
        typical = np.maximum(np.abs(a).mean(axis=1), self.floor)
        scale = location * (typical / location) ** self.exponent
        frame = x.copy()
        for col in self.neighbors:
            if col != self.reference:
                frame[col] = (x[col].to_numpy(float) - level) / scale
        return frame, level, scale


def leave_one_out(
    z: np.ndarray, target: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """One centered ridge path, solved in the smaller of feature and row space.

    ``target`` has one column per output. The intercept is unpenalized. Every
    penalty is scored by its summed squared leave-one-out error. Returns the
    skill, the penalty, the coefficients and the row-deleted predictions.
    """
    n, d = z.shape
    mean = target.mean(axis=0)
    r = target - mean
    dual = n <= d
    ev, vec = np.linalg.eigh(z @ z.T if dual else z.T @ z)
    take = ev > max(1e-10, 1e-12 * ev[-1])
    if not take.any():
        return None
    ev, vec = ev[take], vec[:, take]
    u = vec if dual else (z @ vec) / np.sqrt(ev)
    projection = u.T @ r
    penalties = ev.mean() * np.logspace(-3, 2, 16)
    gains = ev[:, None] / (ev[:, None] + penalties)
    leverage = 1 / n + (u * u) @ gains
    best = np.inf
    index = 0
    loo = target
    for j in range(len(penalties)):
        error = (r - u @ (projection * gains[:, j, None])) / np.maximum(
            1e-9, 1 - leverage[:, j, None]
        )
        loss = np.sum(error**2)
        if loss < best:
            best = loss
            index = j
            loo = target - error
    penalty = penalties[index]
    w = projection / (ev + penalty)[:, None]
    beta = z.T @ (u @ w) if dual else vec @ (np.sqrt(ev[:, None]) * w)
    skill = 1 - best / (np.sum(r * r) * (n / (n - 1)) ** 2)
    return float(skill), float(penalty), beta, loo


def temperature(prior: np.ndarray, scores: np.ndarray, y: np.ndarray) -> float:
    """The multiple of ``scores`` that fits best, by penalized log likelihood."""
    strength = 0.0
    selected = scores[np.arange(len(y)), y]
    for _ in range(20):
        p = special.softmax(prior + strength * scores, axis=1)
        mean = (p * scores).sum(axis=1)
        grad = (selected - mean).sum() - 0.5 * strength
        h = (p * (scores - mean[:, None]) ** 2).sum() + 0.5
        updated = float(np.clip(strength + grad / h, 0, 24))
        if abs(updated - strength) < 1e-8:
            break
        strength = updated
    return strength


class ClassProjection:
    """Class scores for small or wide tables, from one ridge fit per class."""

    def _design(self, x: Any) -> np.ndarray:
        a = x[self.numeric].to_numpy(float)
        z = np.clip((np.where(np.isnan(a), self.mean, a) - self.mean) / self.sd, -5, 5)
        parts = [z, np.isnan(a[:, self.flags]).astype(float)]
        for col, (levels, scale) in self.levels.items():
            codes = levels.get_indexer(x[col])
            block = np.zeros((len(x), len(levels)))
            valid = codes >= 0
            block[np.arange(len(x))[valid], codes[valid]] = scale
            parts.append(block)
        design: np.ndarray = np.column_stack(parts) - self.center
        return design

    def fit(
        self, x: Any, y: np.ndarray, numeric: list[int], cats: Sequence[int]
    ) -> ClassProjection | None:
        n = len(x)
        self.numeric = numeric
        a = x[numeric].to_numpy(float)
        count = np.isfinite(a).sum(0).clip(min=1)
        self.mean = np.nansum(a, 0) / count
        sd = np.sqrt(np.nansum((a - self.mean) ** 2, 0) / count)
        self.sd = np.where(sd > 0, sd, 1)
        self.flags = np.flatnonzero(np.isnan(a).any(0))
        self.levels: dict[int, tuple[Any, float]] = {}
        remaining = min(8192, 3_000_000 // n) - len(numeric) - len(self.flags)
        for col in cats:
            freq = x[col].value_counts(normalize=True)
            if 2 <= len(freq) <= min(remaining, 32):
                # Give each factor about one numeric column's total variance.
                scale = 1 / np.sqrt(max(0.2, 1 - float((freq**2).sum())))
                self.levels[col] = (freq.index, scale)
                remaining -= len(freq)
        if not numeric and not self.levels:
            return None
        self.center: Any = 0
        self.center = self._design(x).mean(axis=0)
        z = self._design(x)
        target = np.eye(int(y.max()) + 1)[y]
        result = leave_one_out(z, target)
        if result is None:
            return None
        self.skill, self.penalty, beta, loo = result
        if self.skill <= 0.01:
            return None
        counts = target.sum(axis=0)
        prior = np.log((counts + 0.5) / (n + 0.5 * len(counts)))
        self.factor = temperature(prior, loo - target.mean(axis=0), y)
        if self.factor <= 0:
            return None
        self.base = prior
        self.slope = self.factor * beta
        return self

    def predict(self, x: Any) -> np.ndarray:
        logits = self.base + np.einsum("ij,jk->ik", self._design(x), self.slope)
        if logits.shape[1] == 2:
            return np.clip(logits[:, 1] - logits[:, 0], -8, 8)
        out: np.ndarray = np.maximum(-12, logits - logits.max(axis=1, keepdims=True))
        return out
