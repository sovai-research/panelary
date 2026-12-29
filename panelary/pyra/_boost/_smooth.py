"""A smooth surface beside the trees on small tables, and how much of it to keep."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from panelary.pyra._boost._confidence import partitions
from panelary.pyra._boost._lazy import distance, special
from panelary.pyra._boost._start import temperature


def column_scales(gain: Any, n: int, *, full: bool = False) -> np.ndarray:
    """Weights for the columns of a distance, from the importances of the trees.

    The inverse participation ratio counts effective columns. When the gains are
    diffuse, or few rows support each feature, the weights stay close to one.
    ``full`` applies the gains without that shrinkage.
    """
    gain = np.asarray(gain, dtype=float)
    if gain.ndim != 1 or not gain.size or not np.isfinite(gain).all() or gain.min() < 0:
        raise ValueError("Expected nonnegative finite feature gains")
    d = len(gain)
    if not gain.sum():
        return np.ones(d)
    relative = gain / gain.mean() + 0.04
    relative /= np.sqrt(np.mean(np.square(relative)))
    if full:
        return relative
    effective = gain.sum() ** 2 / (gain @ gain)
    strength = min(1.0, 1.5 * (1 - effective / d)) * n / (n + 3 * d)
    out: np.ndarray = np.sqrt(1 + max(0.0, strength) * (relative**2 - 1))
    return out


def tree_scales(model: Any, n: int, d: int, mode: str) -> np.ndarray | None:
    if mode == "uniform" or (d < 5 and mode != "weighted"):
        return None
    weights = column_scales(model.feature_importances_, n, full=mode == "weighted")
    if len(weights) != d:
        raise ValueError("Feature gain count differs from the numeric design")
    return weights


def gram(a: np.ndarray, b: np.ndarray, family: str) -> np.ndarray:
    """One kernel. Rows have squared length near one after standardization."""
    k: np.ndarray
    if family == "linear":
        return a @ b.T
    if family == "rough":
        k = np.exp(-distance.cdist(a, b, "euclidean"))
        return k
    if family == "smooth":
        k = np.exp(-0.5 * distance.cdist(a, b, "sqeuclidean")) + 0.25 * (a @ b.T)
        return k
    if family == "additive":
        d = a.shape[1]
        # One-dimensional Gaussian kernels plus their pair interactions.
        k = np.zeros((len(a), len(b)))
        for u, v in zip(a.T, b.T, strict=True):
            k += np.exp((-0.5 * d) * np.square(u[:, None] - v))
        k /= d
        return k * (1 + 0.5 * k)
    raise ValueError("Unknown surface")


Path = tuple[float, float, np.ndarray, np.ndarray, np.ndarray]


def path(k: np.ndarray, target: np.ndarray, penalties: np.ndarray) -> Path:
    """Evaluate all n row deletions for every penalty using one eigensystem.

    For a fixed design and penalty the prediction error when leaving row i out is
    its training residual divided by (1 - leverage_i). This is a training
    statistic. Geometry and penalty selection use the whole fit.
    """
    mean = k.mean(0)
    centered = k - mean[None, :] - mean[:, None] + mean.mean()
    ev, u = np.linalg.eigh(centered)
    # Keep the complete eigensystem. Near-zero directions can mix with the
    # intercept numerically. Dropping only some of them contaminates predictions
    # after division by a small ridge penalty.
    np.maximum(ev, 0.0, out=ev)
    loss, penalty, loo, projection = _select(ev, u, target, penalties)
    alpha = u @ (projection / (ev[:, None] + penalty))
    # Reproject onto the mean-zero subspace. This implements centering on both
    # axes of the query kernel without forming an extra tile.
    alpha -= alpha.mean(0)
    return loss, penalty, loo, alpha, mean @ alpha


def linear_path(z: np.ndarray, target: np.ndarray, penalties: np.ndarray) -> Path:
    """The linear kernel through a thin SVD of the n by d inputs."""
    center = z.mean(0)
    u, s, vh = np.linalg.svd(z - center, full_matrices=False)
    ev = s**2
    loss, penalty, loo, projection = _select(ev, u, target, penalties)
    beta = vh.T @ ((s / (ev + penalty))[:, None] * projection)
    return loss, penalty, loo, beta, center @ beta


def _select(
    ev: np.ndarray, u: np.ndarray, target: np.ndarray, penalties: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """One leverage calculation for either the row or the feature basis."""
    n = len(target)
    residual = target - target.mean(0)
    projection = u.T @ residual
    shrink = ev[:, None] / (ev[:, None] + penalties)
    leverage = 1 / n + np.square(u) @ shrink
    # Batch the small matrix products, including all class contrasts.
    transformed = projection[:, None, :] * shrink[:, :, None]
    fitted = (
        u @ transformed.reshape(len(ev), len(penalties) * target.shape[1])
    ).reshape(n, len(penalties), -1)
    errors = (residual[:, None, :] - fitted) / np.maximum(
        1e-9, 1 - leverage[:, :, None]
    )
    losses = np.einsum("ijk,ijk->j", errors, errors)
    j = int(losses.argmin())
    return float(losses[j]), float(penalties[j]), target - errors[:, j, :], projection


class Surface:
    """A mixture of up to four kernel fits, weighted by row-deleted error."""

    axes: np.ndarray | None
    primal: bool
    mean: np.ndarray
    sd: np.ndarray
    z: np.ndarray
    skill: float
    weight: float
    terms: dict[str, tuple[float, float, np.ndarray]]
    shift: np.ndarray
    classification: bool
    base: np.ndarray
    scale: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        values = (np.where(np.isfinite(x), x, self.mean) - self.mean) / self.sd
        z: np.ndarray = np.clip(values, -8, 8) / np.sqrt(x.shape[1])
        return z if self.axes is None else z * self.axes

    @classmethod
    def learn(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        classification: bool,
        *,
        axes: np.ndarray | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> Surface | None:
        n, d = x.shape
        target = np.eye(int(y.max()) + 1)[y] if classification else y[:, None]
        null = np.square(target - target.mean(0)).sum() * (n / (n - 1)) ** 2
        if null <= 0:
            return None
        self = cls()
        if axes is not None:
            axes = np.asarray(axes, dtype=float)
            if axes.shape != (d,) or not np.isfinite(axes).all() or (axes <= 0).any():
                raise ValueError("Invalid column scales")
        self.axes = axes
        self.primal = d * 2 < n
        count = np.maximum(1, np.isfinite(x).sum(0))
        self.mean = np.nansum(x, 0) / count
        sd = np.sqrt(np.nansum(np.square(x - self.mean), 0) / count)
        self.sd = np.where(sd > 0, sd, 1)
        self.z = self.transform(x)
        families = ["linear", "smooth", "rough"]
        if d > 1 and n * n * d <= 12_000_000:
            families.append("additive")
        penalties = np.logspace(-4 if classification else -7, 2, 13)
        entries = []
        for family in families:
            if family == "linear" and self.primal:
                entries.append(linear_path(self.z, target, penalties))
            else:
                k = gram(self.z, self.z, family)
                entries.append(path(k, target, penalties))
        losses = np.array([entry[0] for entry in entries])
        self.skill = float(1 - losses.min() / null)
        if self.skill <= max(0.015, 3 / n):
            return None
        weights = special.softmax(
            -min(40.0, np.sqrt(n)) * np.log(np.maximum(losses / null, 1e-12))
        )
        weights[weights < 0.025] = 0
        weights /= weights.sum()
        self.terms = {}
        delta = np.zeros_like(target)
        self.shift = np.zeros(target.shape[1])
        for name, w, (_, ridge, loo, alpha, shift) in zip(
            families, weights, entries, strict=True
        ):
            if w:
                self.terms[name] = (float(w), ridge, w * alpha)
                self.shift -= w * shift
                delta += w * (loo - target.mean(0))
        self.classification = classification
        if classification:
            self.base = np.log((target.sum(0) + 0.5) / (n + 0.5 * target.shape[1]))
            self.scale = temperature(self.base, delta, y)
            if self.scale <= 0:
                return None
            self.weight = min(0.5, 0.12 + 0.5 * self.skill)
        else:
            self.base = target.mean(0)
            if diagnostics is not None:
                diagnostics["deleted"] = (self.base + delta)[:, 0]
            self.scale = 1.0
            self.weight = min(0.96, 0.45 + 0.53 * self.skill**2)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        parts = []
        for start in range(0, len(x), 512):
            a = self.transform(x[start : start + 512])
            result = self.shift.copy()[None, :]
            for family, (_, _, coef) in self.terms.items():
                direct = family == "linear" and self.primal
                result = result + (a if direct else gram(a, self.z, family)) @ coef
            parts.append(self.base + self.scale * result)
        result = np.concatenate(parts)
        if not self.classification:
            return result[:, 0]
        if result.shape[1] == 2:
            out: np.ndarray = result[:, 1] - result[:, 0]
            return out
        return result


def _blend_weight(y: np.ndarray, baseline: np.ndarray, alternate: np.ndarray) -> float:
    """Nonnegative log-odds blend. Penalize moving away from the existing fit."""
    delta = alternate - baseline
    idx = (np.arange(len(y)), y)
    lo, hi = 0.0, 0.75
    for _ in range(25):
        w = (lo + hi) / 2
        p = special.softmax(baseline + w * delta, axis=1)
        derivative = np.sum(p * delta) - delta[idx].sum() + 4 * w
        if derivative < 0:
            lo = w
        else:
            hi = w
    gain = (
        special.log_softmax(baseline + lo * delta, axis=1)[idx]
        - special.log_softmax(baseline, axis=1)[idx]
    ).sum()
    return float(lo) if gain - 2 * lo**2 > 1.0 else 0.0


def class_surface(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    holdout: np.ndarray,
    scale: float,
    *,
    members: list[Any],
    primary: Any,
    mode: str,
) -> Surface | None:
    """A surface for classes, kept only if it helps on the holdout folds.

    Each fold is the one its tree member never saw, so both sides of the
    comparison exclude the same rows. Only then is a surface fitted on all rows.
    """
    alternative = np.empty_like(holdout)
    for fold, (train, test) in enumerate(partitions(y, seed)):
        axes = tree_scales(members[fold], len(train), x.shape[1], mode)
        candidate = Surface.learn(x[train], y[train], True, axes=axes)
        if candidate is None:
            prior = np.bincount(y[train]) + 0.5
            alternative[test] = np.log(prior / prior.sum())
        else:
            pred = candidate.predict(x[test])
            if pred.ndim == 1:
                pred = np.column_stack([np.zeros(len(test)), pred])
            alternative[test] = pred
    weight = _blend_weight(y, scale * holdout, alternative)
    if not weight:
        return None
    axes = tree_scales(primary, len(y), x.shape[1], mode)
    surface = Surface.learn(x, y, True, axes=axes)
    if surface is not None:
        surface.weight = min(weight, surface.weight)
    return surface


def path_ratio(
    model: Any, n: int, rate: float, spread: float, skill: float
) -> tuple[float, int, int]:
    """Compare the training loss of the trees to the smooth fit's deleted error.

    The loss of each round is adjusted for the leaves used so far. That is a
    proxy: it ignores repeat use of the same features and adaptively chosen
    splits. Returns the ratio, the best round and the number of leaves.
    """
    loss = np.asarray(model.get_evals_result()["learn"]["RMSE"], dtype=float)
    counts = model.get_tree_leaf_counts()
    weights = model.get_leaf_weights()
    if len(loss) != len(counts) or counts.sum() != len(weights):
        raise ValueError("Inconsistent training path")
    # A regularized leaf with h observations contributes h / (h + lambda) to the
    # trace of a smoother with fixed partitions.
    ridge = model.get_all_params()["l2_leaf_reg"]
    if ridge <= 0 or not np.isfinite(spread) or spread <= 0:
        raise ValueError("Invalid smoothing scale")
    starts = np.r_[0, counts.cumsum()[:-1]].astype(np.intp)
    effective = np.add.reduceat(weights / (weights + ridge), starts)
    cost = rate * np.cumsum(effective) / n
    adjusted = loss / np.maximum(0.1, 1 - 4 * cost)
    i = int(np.argmin(adjusted))
    ratio = float(adjusted[i] / spread / np.sqrt(max(1.0e-6, 1 - skill)))
    if not np.isfinite(ratio):
        raise ValueError("Non-finite training loss ratio")
    return ratio, i + 1, len(weights)


@dataclass
class Adjustment:
    """The share of the smooth correction kept by ``smoothing="adaptive"``."""

    weight: float
    reason: str
    ratio: float | None = None
    round: int = 0
    leaves: int = 0
    columns: tuple[int, ...] = ()
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    @classmethod
    def fit(
        cls, estimator: Any, x: Any, y: np.ndarray, numeric: list[int], rate: float
    ) -> Adjustment:
        if estimator.surface_ is not None:
            return cls(1.0, "keep validated kernel")
        if estimator.effects_ is None and estimator.interactions_ is None:
            return cls(1.0, "no smooth adjustment")
        skill = max(0.0, getattr(estimator.effects_, "skill", 0.0))
        spread = float(np.std(y))
        ratio, step, total = path_ratio(estimator.model_, len(y), rate, spread, skill)
        weight = float(np.clip((ratio - 0.95) / 0.10, 0.0, 1.0))
        self = cls(weight, "training path", ratio, step, total)
        if weight < 1.0 and numeric and max(skill, estimator.offset_.skill) >= 0.8:
            frame = x[numeric]
            self.columns = tuple(numeric)
            self.lower = frame.min().to_numpy(float)
            self.upper = frame.max().to_numpy(float)
        return self

    def outside(self, x: Any) -> np.ndarray | None:
        if not self.columns:
            return None
        values = x[list(self.columns)].to_numpy(float)
        out: np.ndarray = ((values < self.lower) | (values > self.upper)).any(axis=1)
        return out

    def combine(self, x: Any, tree: np.ndarray, smooth: np.ndarray) -> np.ndarray:
        if self.weight == 1.0:
            return smooth
        pred = tree if self.weight == 0.0 else tree + self.weight * (smooth - tree)
        outside = self.outside(x)
        return pred if outside is None else np.where(outside, smooth, pred)

    def info(self) -> dict[str, Any]:
        return {
            "adjustment_weight": self.weight,
            "adjustment_reason": self.reason,
            "adjustment_ratio": self.ratio,
            "adjustment_round": self.round,
            "adjustment_leaves": self.leaves,
            "adjustment_guard": bool(self.columns),
        }
