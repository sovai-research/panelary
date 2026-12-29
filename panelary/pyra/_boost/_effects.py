"""Extra terms beside the trees: penalized main effects, bends and products."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from panelary.pyra._boost._lazy import pd, special
from panelary.pyra._boost._start import leave_one_out, temperature


def residual_weight(logged: float, spread: float, skill: float) -> float:
    """Compare the booster training error to the curve's estimated deleted error."""
    if not np.isfinite(logged) or logged < 0 or not np.isfinite(spread) or spread <= 0:
        raise ValueError("Invalid regression error scale")
    deleted = spread * np.sqrt(max(1e-6, 1 - skill))
    return float(min(1.0, 0.5 * logged / deleted))


def bounded(
    raw: np.ndarray, corrected: np.ndarray, limit: float, weight: float
) -> np.ndarray:
    """Dampen the whole proposed step independently for each row."""
    if limit == 0:
        return raw
    delta = corrected - raw
    out: np.ndarray = raw + (weight * limit) * (delta / np.hypot(delta, limit))
    return out


def share(
    actual: np.ndarray,
    baseline: np.ndarray,
    alternate: np.ndarray,
    prior: float,
    cap: float,
) -> float:
    """Least-squares mixing fraction with a prior measured in residual units."""
    residual = actual - baseline
    change = alternate - baseline
    penalty = (residual @ residual) * 0.02
    denom = change @ change + penalty
    if denom <= 0:
        return 0.0
    return float(np.clip((residual @ change + penalty * prior) / denom, 0, cap))


def log_share(y: np.ndarray, baseline: np.ndarray, alternate: np.ndarray) -> float:
    """Weight a probability mixture by penalized log likelihood of holdout rows."""
    idx = (np.arange(len(y)), y)
    a, b = (np.exp(special.log_softmax(t, axis=1)[idx]) for t in (baseline, alternate))
    diff = b - a
    lo, hi = 0.0, 0.65
    for _ in range(24):
        w = (lo + hi) / 2
        slope = np.sum(diff / np.maximum(1e-100, a + w * diff)) - 12 * (w - 0.2)
        if slope > 0:
            lo = w
        else:
            hi = w
    return lo if lo > 0.025 else 0.0


class Effects:
    """An additive model: a slope per column, bends at three points, categories.

    It keeps a bounded set of columns and coefficients, never the training rows.
    """

    classification = False
    skill: float
    weight: float
    curve_share: float
    beta: np.ndarray
    intercept: np.ndarray
    reference: Any

    def _raw(self, x: Any) -> Any:
        values = x[self.numeric].to_numpy(float)
        filled = np.where(np.isfinite(values), values, self.mean)
        z = np.clip((filled - self.mean) / self.sd, -6, 6)
        blocks = [z, np.isnan(values[:, self.missing]).astype(float)]
        for col, labels, factor in self.levels:
            codes = labels.get_indexer(x[col])
            block = np.zeros((len(x), len(labels)))
            valid = codes >= 0
            block[np.arange(len(x))[valid], codes[valid]] = factor
            blocks.append(block)
        return np.column_stack(blocks)

    def _extend(self, raw: Any) -> np.ndarray:
        # Bends are scaled in the original variable's standard deviation.
        q = raw[:, self.continuous]
        hinges = np.maximum(q[:, :, None] - self.knots, 0.0)
        return np.column_stack([raw, 0.65 * hinges.reshape(len(raw), -1)])

    def _prepare(self, x: Any, cats: Sequence[int]) -> np.ndarray:
        self.numeric = [c for c in x if c not in cats]
        values = x[self.numeric].to_numpy(float)
        count = np.isfinite(values).sum(0).clip(min=1)
        self.mean = np.nansum(values, 0) / count
        sd = np.sqrt(np.nansum((values - self.mean) ** 2, 0) / count)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.missing = np.flatnonzero(np.isnan(values).any(0))
        self.levels: list[tuple[int, Any, float]] = []
        capacity = 160 - len(self.numeric) - len(self.missing)
        for col in cats:
            frequencies = x[col].value_counts(normalize=True)
            if capacity < 2 or len(frequencies) < 2:
                continue
            keep = frequencies.head(min(32, capacity))
            factor = 1.0 / np.sqrt(max(0.2, 1 - float((keep**2).sum())))
            self.levels.append((col, pd.Index(keep.index), factor))
            capacity -= len(keep)
        raw: np.ndarray = self._raw(x)
        bends = [i for i in range(values.shape[1]) if len(np.unique(raw[:, i])) >= 8]
        self.continuous = np.asarray(bends, dtype=int)
        self.knots = np.quantile(raw[:, self.continuous], [0.2, 0.5, 0.8], axis=0).T
        return raw

    @classmethod
    def learn(
        cls,
        x: Any,
        y: np.ndarray,
        cats: Sequence[int],
        classification: bool,
        tree: np.ndarray | None = None,
        smooth: np.ndarray | None = None,
        *,
        work: dict[str, Any] | None = None,
    ) -> Effects | None:
        """Fit the additive model, or return None when it has too little skill.

        ``tree`` and ``smooth`` are earlier predictions for rows left out of the
        fit that made them. They set the weight of this model in the mixture.
        ``work`` collects the design for :class:`Interactions` to reuse.
        """
        self = cls()
        raw = self._prepare(x, cats)
        target = np.eye(int(y.max()) + 1)[y] if classification else y[:, None]
        prior = target.mean(0)
        if not raw.shape[1] or np.all(target == target[:1]):
            return None
        extended = self._extend(raw)
        if work is not None:
            work.update(transform=vars(self).copy(), raw=raw, design=extended)
        center = extended.mean(0)
        z = extended - center
        # The model without bends shares its columns and centering.
        p = raw.shape[1]
        terms = []
        for size in sorted({p, z.shape[1]}):
            result = leave_one_out(z[:, :size], target)
            if work is not None and size == z.shape[1]:
                work["reference"] = result[0] if result is not None else None
            if result is not None:
                terms.append(result)
        if not terms:
            return None
        self.skill = max(a[0] for a in terms)
        if self.skill <= 0.05:
            return None
        errors = np.asarray([1 - t[0] for t in terms])
        weights = special.softmax(
            -min(24, np.sqrt(len(y))) * np.log(np.maximum(1e-12, errors))
        )
        beta = np.zeros((len(center), target.shape[1]))
        estimate = np.zeros_like(target)
        for w, (_, _, coef, deleted) in zip(weights, terms, strict=True):
            beta[: len(coef)] += w * coef
            estimate += w * deleted
        self.curve_share = float(weights[-1]) if len(terms[-1][2]) > p else 0.0
        self.classification = classification
        self.reference = "signal strength"
        if classification:
            base = np.log((target.sum(0) + 0.5) / (len(y) + 0.5 * target.shape[1]))
            scale = temperature(base, estimate - prior, y)
            if scale <= 0:
                return None
            beta *= scale
            self.weight = 0.32
            if tree is not None:
                self.weight = log_share(y, tree, base + scale * (estimate - prior))
                self.reference = "excluded tree logits"
        else:
            base = prior
            self.weight = 0.28 + 0.15 * self.skill
            if smooth is not None:
                self.weight = share(y, smooth, estimate[:, 0], 0.20, 0.7)
                self.reference = "row-deleted surface"
        if self.weight < 0.025:
            return None
        self.beta = beta
        self.intercept = base - center @ beta
        return self

    def combine(self, x: Any, raw: np.ndarray) -> np.ndarray:
        pred = self.intercept + self._extend(self._raw(x)) @ self.beta
        if not self.classification:
            mixture: np.ndarray = raw + self.weight * (pred[:, 0] - raw)
            return mixture
        binary = raw.ndim == 1
        baseline = np.column_stack([np.zeros(len(raw)), raw]) if binary else raw
        mixed: np.ndarray = np.logaddexp(
            np.log1p(-self.weight) + special.log_softmax(baseline, axis=1),
            np.log(self.weight) + special.log_softmax(pred, axis=1),
        )
        return mixed[:, 1] - mixed[:, 0] if binary else mixed


class Interactions(Effects):
    """The additive model plus squares and products, for ordinary regression."""

    active: np.ndarray
    origin: np.ndarray
    i: np.ndarray
    j: np.ndarray
    multiplier: float
    penalty: float
    gain: float

    def _extend(self, raw: Any) -> np.ndarray:
        return self.products(raw, super()._extend(raw))

    def products(self, raw: np.ndarray, a: np.ndarray) -> np.ndarray:
        z = np.clip(raw[:, self.active], -4, 4) - self.origin
        # Do not let a large set of pairs overwhelm the main effects.
        return np.column_stack([a, self.multiplier * z[:, self.i] * z[:, self.j]])

    @classmethod
    def learn(  # type: ignore[override]
        cls,
        x: Any,
        y: np.ndarray,
        cats: Sequence[int],
        *,
        work: dict[str, Any] | None = None,
    ) -> Interactions | None:
        self = cls()
        if work:
            self.__dict__.update(work["transform"])
            raw = work["raw"]
        else:
            raw = self._prepare(x, cats)
        if raw.shape[1] < 2:
            return None
        self.active = np.flatnonzero(np.std(raw, axis=0) > 1e-10)
        if not 2 <= len(self.active) <= 24:
            return None
        self.origin = np.clip(raw[:, self.active], -4, 4).mean(0)
        self.i, self.j = np.triu_indices(len(self.active))
        self.multiplier = 0.8 / np.sqrt(len(self.active))
        full = self.products(raw, work["design"]) if work else self._extend(raw)
        center = full.mean(0)
        z = full - center
        target = y[:, None]
        if np.all(target == target[:1]):
            return None
        if work:
            self.reference = work["reference"]
        else:
            plain = leave_one_out(z[:, : -len(self.i)], target)
            self.reference = plain[0] if plain is not None else None
        if self.reference is None:
            return None
        richer = leave_one_out(z, target)
        if richer is None:
            return None
        self.skill, self.penalty, self.beta, _ = richer
        # The share of the additive model's remaining error that products remove.
        self.gain = 1 - (1 - self.skill) / max(1e-12, 1 - self.reference)
        self.intercept = target.mean(0) - center @ self.beta
        return self

    def estimate(self, x: Any) -> np.ndarray:
        out: np.ndarray = self.intercept + self._extend(self._raw(x)) @ self.beta
        return out[:, 0]


class RefinedCurve(Effects):
    """The additive curve with a tenth of its coefficients moved to the products.

    Neither the tree side of the mixture nor the weight of the curve changes.
    """

    def __init__(self, curve: Effects, pair: Interactions) -> None:
        self.curve = curve
        self.pair = pair
        self.skill = curve.skill
        self.reference = curve.reference
        self.curve_share = curve.curve_share
        self.weight = curve.weight
        a = pair.weight
        self.intercept = (1 - a) * curve.intercept
        self.beta = np.vstack([(1 - a) * curve.beta, np.array([[a]])])

    def _raw(self, x: Any) -> np.ndarray:
        raw: np.ndarray = self.curve._raw(x)
        return raw

    def _extend(self, raw: Any) -> np.ndarray:
        design = self.curve._extend(raw)
        products = self.pair.products(raw, design)
        estimate = (self.pair.intercept + products @ self.pair.beta)[:, 0]
        return np.column_stack([design, estimate])
