"""Class confidence: a scale from holdout trees, and evidence from close rows."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from panelary.pyra._boost._lazy import catboost, linalg, optimize, special

# Bound the search as well as the fitted model. Above EXACT rows the kernel is
# solved on LANDMARKS of them, so no n by n matrix is formed.
EXACT = 2048
LANDMARKS = 512
VOTES = (3, 32)


def partitions(
    y: np.ndarray, seed: int, folds: int = 3
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Split each class evenly, rotating which fold gets the surplus."""
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(y), dtype=np.int32)
    start = 0
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        assignment[idx] = (np.arange(len(idx)) + start) % folds
        start += len(idx)
    for fold in range(folds):
        yield np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)


def crossfit(
    x: Any, y: np.ndarray, cats: Sequence[int], seed: int, threads: int
) -> tuple[list[Any], np.ndarray | None]:
    """Three more classifiers, and raw scores for the rows each one never saw."""
    models: list[Any] = []
    out = np.empty((len(x), int(np.max(y)) + 1), dtype=float)
    for i, (train, holdout) in enumerate(partitions(y, seed)):
        if not (x.iloc[train].nunique(dropna=False) > 1).any():
            return [], None
        model = catboost.CatBoostClassifier(
            iterations=600,
            depth=6,
            random_seed=seed + 11 + i,
            verbose=False,
            allow_writing_files=False,
            thread_count=threads,
            cat_features=cats,
        )
        model.fit(x.iloc[train], y[train])
        value = model.predict(
            x.iloc[holdout], prediction_type="RawFormulaVal", thread_count=threads
        )
        if value.ndim == 1:
            value = np.column_stack((np.zeros_like(value), value))
        out[holdout] = value
        models.append(model)
    return models, out


def inverse_temperature(
    logits: np.ndarray, y: np.ndarray, center: float, penalty: float = 6.0
) -> float:
    """The scale in [0.35, 2.5] that fits best, pulled toward one."""
    delta = logits - center
    observed = delta[np.arange(len(delta)), y]
    lo, hi = 0.35, 2.5
    for _ in range(28):
        scale = (lo + hi) / 2
        prob = special.softmax(center + scale * delta, axis=1)
        gradient = np.sum((prob * delta).sum(axis=1) - observed) + penalty * (scale - 1)
        if gradient < 0:
            lo = scale
        else:
            hi = scale
    return (lo + hi) / 2


def eligible(n: int, d: int, classes: int) -> bool:
    return (
        90 <= n <= 16384 and d <= 1536 and classes <= 128 and n * n * d <= 4_500_000_000
    )


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distances in units of typical training row energy."""
    d = -2 * (a @ b.T)
    d += np.einsum("ij,ij->i", a, a)[:, None]
    d += np.einsum("ij,ij->i", b, b)[None, :]
    # Treat numerical ties the same way for single and batch prediction.
    out: np.ndarray = np.round(np.maximum(d, 0, out=d), 12, out=d)
    return out


def kernel(d: np.ndarray) -> np.ndarray:
    out: np.ndarray = 0.5 * (np.exp(-np.sqrt(d)) + np.exp(-d))
    return out


def votes(d: np.ndarray, labels: np.ndarray, prior: np.ndarray) -> list[np.ndarray]:
    """Class evidence from the 3 and from the 32 nearest training rows.

    Split votes equally between ties on the boundary. Distance weighting cannot
    give a single duplicate more total evidence than k neighbours.
    """
    n, classes = len(d), len(prior)
    kth = np.array(VOTES) - 1
    radii = np.partition(d, kth, axis=1)[:, kth]
    out = []
    for j, k in enumerate(VOTES):
        radius = radii[:, j]
        row, col = np.nonzero(d <= radius[:, None])
        dist = d[row, col]
        ties = dist == radius[row]
        inside = np.bincount(row[~ties], minlength=n)
        boundary = np.bincount(row[ties], minlength=n)
        w = 1 / (dist + 0.05 * radius[row] + 1e-10)
        w[ties] *= ((k - inside) / boundary)[row[ties]]
        w *= (k / np.bincount(row, weights=w, minlength=n))[row]
        count = np.bincount(
            row * classes + labels[col], weights=w, minlength=n * classes
        )
        out.append(np.log1p(count.reshape(n, classes) / prior) - np.log1p(k))
    return out


class Neighborhood:
    """A regularized kernel classifier and local votes on the same distances."""

    def __init__(self, x: np.ndarray, y: np.ndarray, seed: int) -> None:
        n, d = x.shape
        count = np.maximum(1, np.isfinite(x).sum(axis=0))
        self.mean = np.nansum(x, axis=0) / count
        sd = np.sqrt(np.nansum((x - self.mean) ** 2, axis=0) / count)
        # Reduce the influence of very rare coordinates on wide tables.
        floor = 0.2 * np.quantile(sd, 0.75) if d >= 128 else 0.0
        self.scale = np.where(sd > 0, np.maximum(sd, floor), 1.0)
        self.norm = 1.0
        z = self.transform(x)
        self.norm = max(1e-8, float(np.sqrt(np.sum(z * z) / n)))
        self.z = z / self.norm
        self.labels = y
        classes = int(y.max()) + 1
        self.prior = (np.bincount(y) + 0.5) / (n + 0.5 * classes)
        target = np.eye(classes)[y] - self.prior
        self.centers: np.ndarray | None = None
        if n <= EXACT:
            gram = kernel(distances(self.z, self.z))
            gram.flat[:: n + 1] += 0.05
            rhs = target
        else:
            # Nystrom features with a kernel penalty in the landmark basis. The
            # solve never involves all n columns.
            self.centers = np.random.default_rng(seed).choice(
                n, LANDMARKS, replace=False
            )
            basis = self.z[self.centers]
            design = kernel(distances(self.z, basis))
            gram = design.T @ design + 0.05 * design[self.centers]
            gram.flat[:: LANDMARKS + 1] += 1e-7
            rhs = design.T @ target
        self.beta = linalg.cho_solve(linalg.cho_factor(gram), rhs)

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (np.where(np.isfinite(x), x, self.mean) - self.mean) / self.scale
        out: np.ndarray = np.clip(z, -5, 5) / self.norm
        return out

    def features(self, x: np.ndarray) -> np.ndarray:
        result = np.empty((len(x), len(self.prior), len(VOTES) + 1))
        step = max(1, min(512, 1_048_576 // len(self.z)))
        for a in range(0, len(x), step):
            block = slice(a, a + step)
            d = distances(self.transform(x[block]), self.z)
            local = votes(d, self.labels, self.prior)
            if self.centers is not None:
                d = d[:, self.centers]
            smooth = kernel(d) @ self.beta
            result[block] = np.stack([*local, 5.0 * smooth], axis=2)
        return result


def _weigh(
    y: np.ndarray, features: np.ndarray, holdout: np.ndarray | None, slope: float
) -> tuple[float, np.ndarray, Any, float] | None:
    """Fit a few nonnegative coefficients by penalized multinomial loss."""
    n, classes, _ = features.shape
    log_prior = np.log((np.bincount(y) + 0.5) / (n + 0.5 * classes))
    base: Any = log_prior
    if holdout is not None:
        base = 0.0
        features = np.concatenate([holdout[:, :, None], features], axis=2)
    origin = np.zeros(features.shape[2])
    initial = origin.copy()
    penalty = np.full(len(origin), 3.0)
    bounds = [(0.0, 4.0)] * len(origin)
    if holdout is not None:
        origin[0], initial[0], penalty[0], bounds[0] = 1.0, slope, 12.0, (0.35, 2.5)
    idx = np.arange(n), y

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        delta = weights - origin
        logits = base + np.einsum("ijk,k->ij", features, weights)
        logp = special.log_softmax(logits, axis=1)
        loss = -logp[idx].sum() + 0.5 * np.dot(penalty, delta**2)
        residual = np.exp(logp)
        residual[idx] -= 1
        gradient = np.einsum("ij,ijk->k", residual, features) + penalty * delta
        return loss, gradient

    start = objective(initial)[0]
    result = optimize.minimize(
        objective, initial, jac=True, method="L-BFGS-B", bounds=bounds
    )
    gain = start - result.fun
    # Pay for the extra model only with clear incremental evidence.
    if not result.success or gain < max(6.0, 0.005 * start):
        return None
    if holdout is not None:
        return float(result.x[0] / slope), result.x[1:], 0.0, float(gain)
    # Some wide or rare-label problems have no holdout tree predictions. Keep
    # the direct fit and blend toward the fitted local distribution.
    weight = min(0.65, gain / start)
    if weight < 0.15:
        return None
    return 1.0 - weight, weight * result.x, weight * log_prior, float(gain)


class LocalEvidence:
    """Adds what close training rows say about the class to the tree scores."""

    def __init__(
        self, fit: tuple[float, np.ndarray, Any, float], training: Neighborhood
    ) -> None:
        self.tree, self.weights, self.intercept, self.gain = fit
        self.training = training

    @classmethod
    def learn(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        seed: int,
        holdout: np.ndarray | None,
        slope: float,
    ) -> LocalEvidence | None:
        # Reuse the folds of the tree scores. Each transformation and every local
        # prediction excludes the entire validation fold.
        views = np.empty((len(x), int(y.max()) + 1, len(VOTES) + 1))
        for train, test in partitions(y, seed):
            neighborhood = Neighborhood(x[train], y[train], seed)
            views[test] = neighborhood.features(x[test])
        fit = _weigh(y, views, holdout, slope)
        return None if fit is None else cls(fit, Neighborhood(x, y, seed))

    def combine(self, x: np.ndarray, raw: np.ndarray) -> np.ndarray:
        z = self.training.features(x)
        correction = self.intercept + np.einsum("ijk,k->ij", z, self.weights)
        if raw.ndim == 1:
            correction = correction[:, 1] - correction[:, 0]
        out: np.ndarray = self.tree * raw + correction
        return out
