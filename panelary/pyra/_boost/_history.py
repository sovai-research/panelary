"""What was known at each decision: earlier outcomes, on their release clock."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from numbers import Real
from typing import Any

import numpy as np

from panelary.core.panel_frame import PanelFrame
from panelary.pyra._boost._lazy import pd

HISTORY = ("__pyra_prior", "__pyra_mean", "__pyra_last", "__pyra_support")


def axes(x: Any, entity: str | None, time: str | None) -> tuple[Any, Any]:
    """The keys of a panel, which a :class:`PanelFrame` already carries."""
    if isinstance(x, PanelFrame):
        own = x.entity_col, x.time_col
        if entity not in (None, own[0]) or time not in (None, own[1]):
            raise ValueError(
                f"Conflicting panel axes: the PanelFrame is keyed by {own[0]!r} and "
                f"{own[1]!r}, not by entity={entity!r} and time={time!r}"
            )
        return own
    return entity, time


@contextmanager
def _one_clock() -> Iterator[None]:
    """Explain a comparison between a number and a date, or between time zones."""
    try:
        yield
    except TypeError as e:
        raise ValueError(
            "time, known_at, available_at and as_of must share one clock: all "
            "numbers, all dates, or all dates with a time zone"
        ) from e


class History:
    """The released outcomes of a panel, and the features built from them.

    Every row, in training and in prediction, reads only outcomes released by its
    own decision time. ``active`` is False for a target with three or more
    classes, which gets no outcome features.
    """

    def __init__(
        self,
        x: Any,
        features: Sequence[Any] | None,
        target: Any,
        known_at: Any,
        as_of: Any,
        entity: Any,
        time: Any,
        available_at: Any,
    ) -> None:
        self.entity, self.time = axes(x, entity, time)
        self.target = target
        self.known = known_at
        self.available = available_at
        self.as_of = as_of
        required = {
            "entity": self.entity,
            "time": self.time,
            "target": target,
            "known_at": known_at,
            "features": features,
            "as_of": as_of,
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise ValueError(f"A panel fit also needs {', '.join(missing)}")
        if pd.isna(as_of):
            raise ValueError("as_of must be a date or a number, not a missing value")
        if features is None or isinstance(features, str):
            raise ValueError("features must be a list of column names")
        self.features = list(features)
        fields = self.columns(training=True)
        if (
            not self.features
            or len(set(fields)) != len(fields)
            or set(fields).intersection(HISTORY)
        ):
            raise ValueError(
                "Name at least one feature, and give entity, time, target, known_at, "
                "available_at and every feature a column of its own"
            )
        self.categories: dict[int, Any] = {}
        self.local_weights: dict[Any, float] = {}

    def columns(self, *, training: bool) -> list[Any]:
        """The columns that a fit or a prediction reads."""
        out = [self.entity, self.time, *self.features]
        if training:
            out += [self.target, self.known]
        if self.available is not None:
            out.append(self.available)
        return out

    def pool_rare(self, x: Any) -> None:
        for i, keep in self.categories.items():
            x[i] = x[i].where(x[i].isin(keep), "other:")

    def check(self, x: Any) -> None:
        keys = [self.entity, self.time]
        if x[keys].isna().any().any():
            raise ValueError("Entity and time must not be missing")
        if x.duplicated(keys).any():
            raise ValueError("Each entity needs at most one row per time")
        if self.available is not None:
            release = x[self.available]
            with _one_clock():
                late = release.isna() | (release > x[self.time])
            if late.any():
                raise ValueError("Features must be available by each decision date")

    def dates(self, x: Any, training: bool = False) -> Any:
        """``x`` with every clock column as datetimes, on a calendar clock."""
        if not self.date_clock:
            return x
        x = x.copy(deep=False)
        clocks = [self.time, self.available] + ([self.known] if training else [])
        for key in clocks:
            if key is not None and key in x:
                if pd.api.types.is_numeric_dtype(x[key]):
                    raise ValueError("Numeric and calendar clocks cannot be mixed")
                x[key] = pd.to_datetime(x[key], errors="raise")
        return x

    def training(self, x: Any) -> tuple[Any, np.ndarray]:
        """The rows decided before ``as_of`` whose outcome was known by then."""
        times = x[self.time]
        if times.isna().any():
            raise ValueError("Missing decision date")
        self.date_clock = pd.api.types.is_datetime64_any_dtype(times) or (
            pd.api.types.infer_dtype(times, skipna=True) in ("datetime", "date")
        )
        if self.date_clock:
            if isinstance(self.as_of, Real):
                raise ValueError("Numeric and calendar clocks cannot be mixed")
            self.as_of = pd.Timestamp(self.as_of)
            x = self.dates(x, training=True)
            times = x[self.time]
        elif not pd.api.types.is_numeric_dtype(times):
            raise ValueError("Use a datetime or numeric panel clock")
        # Select only observable rows before inspecting features, keys or labels.
        with _one_clock():
            eligible = (times < self.as_of) & (x[self.known] <= self.as_of)
        # A pending target may change an int to float. An appended text feature may
        # change a numeric column to object. Infer the types again on the prefix.
        rows = x.loc[eligible].dropna(subset=[self.target]).copy().infer_objects()
        if len(rows) < 2:
            raise ValueError(
                f"{len(rows)} row(s) have a decision before as_of={self.as_of} and an "
                "outcome known by then. A fit needs at least two."
            )
        self.check(rows)
        with _one_clock():
            early = rows[self.known] <= rows[self.time]
        if early.any():
            raise ValueError("Forecast labels must arrive after the decision")
        rows = rows.sort_values([self.time, self.entity]).reset_index(drop=True)
        return rows, rows[self.target].to_numpy()

    def learn(self, x: Any, y: np.ndarray, kind: str) -> Any:
        """Store the released outcomes, and return the training features."""
        self.active = kind != "multiclass"
        if self.active:
            # A stable sort resolves ties in release time by observation order. The
            # arrays contain only known outcomes and no training features.
            ledger = x[[self.entity, self.known]].copy()
            ledger["__pyra_mean"] = y
            ledger = ledger.sort_values(self.known, kind="stable")

            def events(rows: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                labels = rows["__pyra_mean"].to_numpy(float)
                return rows[self.known].to_numpy(), np.r_[0.0, labels.cumsum()], labels

            self.overall = events(ledger)
            self.events = {
                g: events(rows)
                for g, rows in ledger.groupby(self.entity, sort=False, observed=True)
            }
        return self._features(x)

    def calibrate(
        self, estimator: Any, rows: Any, design: Any, y: np.ndarray, categorical: Any
    ) -> tuple[float, int]:
        """Estimate reliance on the last released outcome, holding out whole dates.

        A prefix probe gets only labels released by the first holdout date. During
        the suffix replay the fitted probe stays fixed. History features are
        updated as outcomes become available at each later decision.
        """
        times = rows[self.time]
        dates = times.unique()
        if len(dates) < 12:
            return 1.0, 0
        cutoff = dates[-min(40, max(4, len(dates) // 5))]
        prefix = (times < cutoff) & (rows[self.known] <= cutoff)
        check = (times >= cutoff) & (design["__pyra_support"] > 0)
        if prefix.sum() < 32 or check.sum() < 24:
            return 1.0, 0
        probe = type(estimator)(
            task="regression",
            offset=estimator.offset,
            engine=estimator.engine,
            stabilize="none",
            seed=estimator.seed,
            threads=estimator.threads,
            depth=estimator.depth,
            learning_rate=estimator.learning_rate,
            iterations=min(160, estimator.iterations or 160),
        ).fit(
            rows.loc[prefix],
            entity=self.entity,
            time=self.time,
            target=self.target,
            features=self.features,
            known_at=self.known,
            as_of=cutoff,
            available_at=self.available,
            categorical=categorical,
        )
        check_x = design.loc[check]
        anchor = check_x["__pyra_last"].to_numpy()
        change = probe._score(check_x) - anchor
        response = y[check] - anchor
        if estimator.stabilize == "pooled":
            ids = rows.loc[check, self.entity]
            weight, count, self.local_weights = pooled_weights(
                change, response, times[check], ids
            )
            return weight, count
        return correction_weight(change, response, times[check])

    def query(self, x: Any) -> Any:
        x = self.dates(x)
        self.check(x)
        with _one_clock():
            early = x[self.time] < self.as_of
        if early.any():
            raise ValueError(
                "A frozen model cannot predict before its training cutoff, "
                f"as_of={self.as_of}"
            )
        return x

    def transform(self, x: Any) -> Any:
        return self._features(self.query(x))

    def _features(self, x: Any) -> Any:
        result = x[self.features].reset_index(drop=True).copy()
        if not self.active:
            return result
        # Every row uses its own earlier prefix. The global prior obeys exactly the
        # same release clock as the entity mean, including simultaneous releases.
        t = x[self.time].to_numpy()
        release, total, _ = self.overall
        n = np.searchsorted(release, t, side="right")
        prior = np.divide(total[n], n, out=np.full(len(n), np.nan), where=n > 0)
        support = np.zeros(len(x))
        means = prior.copy()
        last = prior.copy()
        groups = x.groupby(self.entity, sort=False, observed=True).indices
        for key, idx in groups.items():
            if key not in self.events:
                continue
            release, total, labels = self.events[key]
            count = np.searchsorted(release, t[idx], side="right")
            support[idx] = count
            means[idx] = (total[count] + 5 * prior[idx]) / (count + 5)
            last[idx] = np.where(count > 0, labels[count - 1], prior[idx])
        columns = (prior, means, last, np.log1p(support))
        for name, val in zip(HISTORY, columns, strict=True):
            result[name] = val
        return result


def correction_weight(
    change: np.ndarray, response: np.ndarray, times: Any
) -> tuple[float, int]:
    """One-dimensional least squares with a one-standard-error discount by date."""
    codes, dates = pd.factorize(times)
    n = len(dates)
    energy = float(change @ change)
    if n < 3 or energy <= 0:
        return 1.0, 0
    scale = float(change @ response) / energy
    # Collapse score contributions within a date. A common shock across entities
    # supplies one unit of evidence, regardless of panel width.
    scores = np.bincount(codes, weights=change * (response - scale * change))
    se = np.sqrt(n / (n - 1) * (scores @ scores)) / energy
    return float(np.clip(scale - se, 0, 1)), n


def pooled_weights(
    change: np.ndarray, response: np.ndarray, times: Any, ids: Any
) -> tuple[float, int, dict[Any, float]]:
    """Estimate the fraction of a proposed change to keep for each entity.

    Shrink toward a pooled estimate measured in each series' local units. A large
    series or an isolated forecast jump should not set the weight for the entire
    panel. The intercept remains the last released outcome.
    """
    n = len(pd.unique(times))
    if n < 3:
        return 1.0, 0, {}
    codes, levels = pd.factorize(ids)
    count = np.bincount(codes)
    # The ratio is invariant to units within an entity. Avoid underflow in the
    # squares or overflow in count / energy for near-zero groups.
    magnitude = np.zeros(len(levels))
    np.maximum.at(magnitude, codes, np.maximum(np.abs(change), np.abs(response)))
    extreme = (magnitude > 0) & ((magnitude < 1e-100) | (magnitude > 1e100))
    if extreme.any():
        units = np.where(extreme, magnitude, 1.0)[codes]
        change, response = change / units, response / units
    energy = np.bincount(codes, weights=change**2)
    product = np.bincount(codes, weights=change * response)
    variation = np.bincount(codes, weights=response**2)
    denom = energy + variation
    norm = np.divide(count, denom, where=denom > 0, out=np.zeros_like(denom))
    information = energy * norm
    signal = product * norm
    if not information.sum() > 0:
        return 1.0, 0, {}
    # Two equivalent dates toward the full change, twelve observations per entity
    # toward the common fraction. No extrapolation past either end.
    prior = 2 * count.sum() / n
    common = float(np.clip((signal.sum() + prior) / (information.sum() + prior), 0, 1))
    local = np.clip((signal + 12 * common) / (information + 12), 0, 1)
    return common, n, dict(zip(levels, local.tolist(), strict=True))
