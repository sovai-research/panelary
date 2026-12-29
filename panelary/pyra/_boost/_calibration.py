"""How much of a forecast change to keep, learned from a log of earlier forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from panelary.pyra._boost._history import axes
from panelary.pyra._boost._input import numbers, read
from panelary.pyra._boost._lazy import pd


def _clock(rows: Any, time: Any, known: Any, cutoff: Any) -> tuple[Any, Any, Any]:
    """Reject string ordering and mixing numeric ticks with calendar dates."""
    if not pd.api.types.is_scalar(cutoff) or pd.isna(cutoff):
        raise ValueError("Change calibration needs an as_of cutoff")
    t, k = rows[time], rows[known]
    if t.isna().any():
        raise ValueError("Missing forecast time")
    if not len(rows):
        return t, k, cutoff
    if pd.api.types.is_numeric_dtype(t):
        if (
            not isinstance(cutoff, Real)
            or not np.isfinite(cutoff)  # type: ignore[call-overload]
            or not np.isfinite(t).all()
            or (k.notna().any() and not pd.api.types.is_numeric_dtype(k))
        ):
            raise ValueError("Use numeric ticks for both clocks and the cutoff")
        if not k.notna().any():
            k = pd.Series(np.nan, index=t.index)
        return t, k, cutoff
    is_date = pd.api.types.is_datetime64_any_dtype(t) or pd.api.types.infer_dtype(
        t
    ) in ("datetime", "date")
    if (
        not is_date
        or isinstance(cutoff, Real)
        or (k.notna().any() and pd.api.types.is_numeric_dtype(k))
    ):
        raise ValueError("Use consistent datetime or numeric clocks")
    t = pd.to_datetime(t)
    if k.notna().any():
        k = pd.to_datetime(k)
    else:
        k = pd.Series(pd.NaT, index=t.index, dtype=t.dtype)
    return t, k, pd.Timestamp(cutoff)


def _finite(values: Any) -> np.ndarray:
    a = numbers(values)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite change calibration value")
    return a


@dataclass(frozen=True)
class ChangeCalibration:
    """One share in [0, 1] for the distance between a forecast and a reference."""

    reference: Any
    weight: float
    rows: int
    reason: str
    cutoff: Any

    @classmethod
    def fit(
        cls,
        model: Any,
        history: Any,
        reference: Any,
        as_of: Any,
        forecast: Any,
        target: Any,
        known_at: Any,
        time: Any,
        entity: Any,
    ) -> ChangeCalibration:
        panel = model.panel_
        features = panel.features if panel is not None else model.feature_names_
        if reference not in features or reference in model.categorical_:
            raise ValueError("Name a numeric input feature as the current reference")
        if panel is not None:
            if as_of is None:
                as_of = panel.as_of
            elif panel.date_clock:
                as_of = pd.Timestamp(as_of)
            if as_of != panel.as_of:
                raise ValueError("Use the fitted panel cutoff for calibration")
            time = panel.time if time is None else time
            entity = panel.entity if entity is None else entity
            target = panel.target if target is None else target
            known_at = panel.known if known_at is None else known_at
        entity, time = axes(history, entity, time)
        rows = read(history)
        if entity is None and "entity" in rows:
            entity = "entity"
        time = "time" if time is None else time
        target = "target" if target is None else target
        known_at = "known_at" if known_at is None else known_at
        keys = [time] if entity is None else [time, entity]
        fields = keys + [known_at, reference, forecast, target]
        missing = [name for name in fields if name not in rows]
        if missing or len(set(fields)) != len(fields):
            raise ValueError(
                "Provide distinct forecast, reference, target and clock columns. "
                f"Not in the log: {missing}"
            )
        t, k, cutoff = _clock(rows, time, known_at, as_of)
        if not len(rows) or not k.notna().any():
            return cls(reference, 1.0, 0, "no released forecasts", cutoff)
        use = (t < cutoff) & (k <= cutoff)
        if not use.any():
            return cls(reference, 1.0, 0, "no released forecasts", cutoff)
        if (k[use] <= t[use]).any():
            raise ValueError("Each outcome must arrive after its forecast")
        # Later corrections, including missing outcomes, have no say in this fit.
        eligible = rows.loc[use, fields].copy().infer_objects()
        eligible[time] = t[use]
        eligible[known_at] = k[use]
        releases = [*keys, known_at]
        if eligible[keys].isna().any(axis=None) or eligible.duplicated(releases).any():
            raise ValueError("Require unique, non-null decision and release keys")
        eligible = eligible.sort_values(releases)
        if eligible.duplicated(keys).any():
            made = eligible.groupby(keys, observed=True)[[forecast, reference]]
            if (made.nunique(dropna=False) > 1).any(axis=None):
                raise ValueError(
                    "An outcome revision cannot change an earlier forecast or reference"
                )
            eligible = eligible.drop_duplicates(keys, keep="last")
        r = _finite(eligible[reference])
        with np.errstate(over="ignore", invalid="ignore"):
            change = _finite(eligible[forecast]) - r
            actual = _finite(eligible[target]) - r
            square = float(change @ change)
            cross = float(change @ actual)
        if not np.isfinite([square, cross]).all():
            raise ValueError("Rescale the released values before calibrating")
        if square == 0:
            return cls(reference, 1.0, len(r), "no proposed change", cutoff)
        weight = float(np.clip(cross / square, 0, 1))
        return cls(reference, weight, len(r), "released forecasts", cutoff)

    def apply(self, frame: Any, forecast: np.ndarray) -> np.ndarray:
        reference = _finite(frame[self.reference])
        if self.weight == 1:
            return forecast
        if self.weight == 0:
            return reference.copy()
        out: np.ndarray = reference + self.weight * (forecast - reference)
        return out

    def info(self) -> dict[str, Any]:
        return {
            "change_reference": str(self.reference),
            "change_weight": self.weight,
            "change_rows": self.rows,
            "change_reason": self.reason,
            "change_cutoff": str(self.cutoff),
        }
