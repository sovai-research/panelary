"""Outcomes that arrive two ticks later: pool the errors of released changes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from panelary.pyra._boost._history import History
from panelary.pyra._boost._input import numbers
from panelary.pyra._boost._lazy import pd


def _match(
    rows: Any,
    history: History,
    y: np.ndarray,
    ids: Any,
    groups: np.ndarray,
    categorical: Sequence[Any],
    supplied: dict[int, Any] | None,
) -> tuple[dict[int, Any], str | None]:
    """Find the features that repeat an earlier released outcome exactly."""
    # Ranks count observed clock ticks, including releases without a decision.
    clock, levels = pd.factorize(
        pd.concat([rows[history.time], rows[history.known]]), sort=True
    )
    t, k = np.split(clock, 2)
    if not np.all(k - t == 2):
        return {}, "requires outcomes released two ticks after each decision"
    numeric = [
        key
        for key in history.features
        if key not in categorical and pd.api.types.is_numeric_dtype(rows[key])
    ]
    if supplied is not None:
        _check_supplied(supplied, numeric)
        numeric = [supplied[i] for i in sorted(supplied)]
    if not 2 <= len(numeric) <= 32:
        return {}, "need 2 to 32 numeric features"
    a = numbers(rows[numeric])
    good = np.isfinite(a).all(axis=0)
    # A sparse calendar never needs a dense entity by date allocation. Screen
    # fields on a small suffix, then verify every overlapping observation.
    released = pd.Index(k * len(ids) + groups)
    key = t * len(ids) + groups
    probe = np.arange(max(0, len(t) - 128), len(t))
    matches: dict[int, Any] = {}
    lags = sorted(supplied) if supplied is not None else range(min(len(levels), 97))
    for lag in lags:
        delta = int(lag) * len(ids)
        prior = released.get_indexer(key[probe] - delta)
        overlap = prior >= 0
        possible = np.flatnonzero(
            good & np.all(a[probe[overlap]] == y[prior[overlap], None], axis=0)
        )
        if not len(possible):
            continue
        prior = released.get_indexer(key - delta)
        overlap = prior >= 0
        if overlap.sum() < 6 or np.unique(t[overlap]).size < 3:
            continue
        past = y[prior[overlap]]
        if np.ptp(past) == 0:
            continue
        found = [
            numeric[j]
            for j in possible
            if (supplied is None or numeric[j] == supplied[lag])
            and np.array_equal(a[overlap, j], past)
        ]
        if len(found) == 1:
            matches[int(lag)] = found[0]
        if lag == 0 and 0 not in matches:
            break
    if supplied is not None and matches != supplied:
        raise ValueError("Specified lag features do not match released outcomes")
    if 0 not in matches or len(matches) < 2:
        return {}, "no unique current observation and earlier lag"
    if len(set(matches.values())) != len(matches):
        return {}, "no unique current observation and earlier lag"
    return dict(list(matches.items())[:8]), None


def _check_supplied(supplied: Any, numeric: list[Any]) -> None:
    if (
        not isinstance(supplied, dict)
        or not 2 <= len(supplied) <= 8
        or 0 not in supplied
        or any(
            isinstance(i, bool)
            or not isinstance(i, Integral)
            or int(i) not in range(97)
            for i in supplied
        )
        or any(key not in numeric for key in supplied.values())
        or len(set(supplied.values())) != len(supplied)
    ):
        raise ValueError(
            "Use distinct numeric lag features keyed by 0 and up to seven lags "
            "from 1 to 96"
        )


@dataclass(frozen=True)
class LagForecast:
    """A pooled forecast of the change from the current reading, per entity."""

    ids: Any
    entity: Any
    lags: dict[int, Any]
    beta: np.ndarray
    drift: np.ndarray
    residual: np.ndarray

    @classmethod
    def learn(
        cls,
        history: History,
        rows: Any,
        y: np.ndarray,
        categorical: Sequence[Any] = (),
        supplied: dict[int, Any] | None = None,
        *,
        recent: bool = False,
    ) -> tuple[LagForecast | None, str | None]:
        """Return the forecast, or None and the reason it does not apply.

        ``recent`` takes the drift and the noise of an entity from its last five
        errors instead of its whole history.
        """
        if not 12 <= len(rows) <= 100_000:
            return None, "requires 12 to 100000 released rows"
        groups, ids = pd.factorize(rows[history.entity], sort=False)
        match, reason = _match(rows, history, y, ids, groups, categorical, supplied)
        if not match:
            return None, reason
        data = rows[list(match.values())].to_numpy(float)
        d = np.column_stack((data[:, 1:], y)) - data[:, :1]
        largest = np.max(abs(d))
        if not np.isfinite(largest) or largest == 0:
            return None, "no finite variation in past changes"
        d /= largest
        counts = np.bincount(groups)
        rms = np.sqrt(np.bincount(groups, weights=d[:, -1] ** 2) / counts)
        units = np.maximum(rms, np.max(rms) * 1e-7)
        if not np.any(units):
            return None, "all released outcomes match the reference"
        d /= units[groups, None]
        # Eliminate the entity intercepts with grouped sums. For a fixed slope
        # vector each intercept gets one observation of pooled drift.
        sums = np.column_stack([np.bincount(groups, weights=v) for v in d.T])
        centers = (sums + d.mean(axis=0)) / (counts[:, None] + 1)
        normal = d.T @ (d - centers[groups])
        diagonal = np.maximum(normal.diagonal()[:-1], 0.01 * normal[-1, -1])
        penalty = 4 * diagonal / len(d)
        lhs = normal[:-1, :-1] + np.diag(penalty)
        try:
            beta = np.linalg.solve(lhs, normal[:-1, -1])
        except np.linalg.LinAlgError:
            return None, "singular lag system"
        bias = centers[:, -1] - centers[:, :-1] @ beta
        raw_error = d[:, -1] - d[:, :-1] @ beta
        if recent:
            # Within each entity release order equals decision order on the verified
            # two-tick clock. Gather at most five residuals.
            order = np.argsort(groups, kind="stable")
            indices = np.cumsum(counts)[:, None] - np.arange(1, 6)
            valid = np.arange(5) < counts[:, None]
            window = np.where(valid, raw_error[order[indices.clip(min=0)]], np.nan)
            bias = 0.5 * np.nanmedian(window, axis=1)
            noise = 2 * np.sqrt(np.nanmean(window**2, axis=1))
        else:
            error = raw_error - bias[groups]
            energy = np.bincount(groups, weights=error**2)
            noise = np.sqrt((energy + 3 * np.mean(error**2)) / (counts + 3))
        drift = bias * units * largest
        residual = noise * units * largest
        if not all(np.isfinite(v).all() for v in (drift, residual, beta)):
            return None, "nonfinite lag estimates"
        return cls(ids, history.entity, match, beta, drift, residual), None

    def info(self) -> dict[str, Any]:
        return {
            "lag_features": {str(k): str(v) for k, v in self.lags.items()},
            "lag_coefficients": self.beta.tolist(),
            "lag_entities": len(self.ids),
        }

    def estimate(self, rows: Any, base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = numbers(rows[list(self.lags.values())])
        keys = self.ids.get_indexer(rows[self.entity])
        use = (keys >= 0) & np.isfinite(x).all(axis=1)
        idx = keys[use]
        values = x[use]
        reference = base.copy()
        reference[use] = (
            values[:, 0]
            + ((values[:, 1:] - values[:, :1]) * self.beta).sum(axis=1)
            + self.drift[idx]
        )
        scale = np.full(len(keys), np.nan)
        scale[use] = self.residual[idx]
        return reference, scale

    def combine(self, rows: Any, base: np.ndarray, *, components: bool = False) -> Any:
        """Mix in the trees: up to 75 percent of the way, less when they disagree."""
        ref, scale = self.estimate(rows, base)
        use = np.isfinite(scale) & np.isfinite(ref)
        delta = base[use] - ref[use]
        # hypot avoids squaring large raw measurements. When the residual scale is
        # zero, trust the lag forecast, including exact agreement.
        denom = np.hypot(scale[use], delta)
        q = np.divide(scale[use], denom, where=denom > 0, out=np.zeros_like(denom))
        out = base.copy()
        out[use] = ref[use] + 0.75 * delta * q**2
        if not components:
            return out
        weights = np.ones(len(out))
        weights[use] = 0.75 * q**2
        return {
            "trees": base,
            "lag_forecast": np.where(use, ref, np.nan),
            "lag_scale": scale,
            "tree_weight": weights,
            "prediction": out,
        }
