"""Matched rolling origins for each series, including historical data vintages."""

from __future__ import annotations

import hashlib
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ._inputs import Prepared, prepare
from ._internal._meter import billed, note_size
from ._plan import _digest
from ._profile import channel_profile
from ._temporal import _check_reports, _forecast_origins, _origin_histories, _visible

_BLOCKS = 6
_INITIAL = 16
_BASE = "forecast_a"


def _controls(x: np.ndarray, h: int, period: int | None) -> dict[str, np.ndarray]:
    result = {
        "last": np.full(h, x[-1]),
        "drift": x[-1] + np.arange(1, h + 1) * (x[-1] - x[0]) / (len(x) - 1),
        "mean": np.full(h, x.mean()),
    }
    if period and 1 < period <= len(x) // 2:
        result["seasonal"] = np.resize(x[-period:], h)
    return result


@dataclass
class _Trial:
    """One target and entity. No pooling of validation outcomes across entities."""

    position: int
    name: str
    frame: pl.DataFrame
    errors: list[dict[str, np.ndarray]] = field(default_factory=list)
    period: int | None = None
    stop: int = 0

    def observe(
        self, past: pl.DataFrame, native: pl.DataFrame, tim: str, h: int, season: int
    ) -> int:
        # The target can arrive with a lag. Match *forecast timestamps*,
        # never positions in the final, possibly revised, table.
        if len(past) < _INITIAL or native[tim].null_count():
            return 0
        clock = self.frame[tim].to_physical().to_numpy()
        predicted = native[tim].to_physical().to_numpy()
        start = int(np.searchsorted(clock, predicted[0]))
        if start < self.stop or not np.array_equal(clock[start : start + h], predicted):
            return 0
        x = past[self.name].cast(pl.Float64).to_numpy()
        if not self.errors:
            # Infer only from the first training prefix. Keep that period
            # fixed across the six validation blocks and the final forecast.
            self.period = season if season > 1 else channel_profile(x)["period"]
        truth = self.frame[self.name].slice(start, h).cast(pl.Float64).to_numpy()
        controls = _controls(x, h, self.period)
        preds = {_BASE: native["mean"].to_numpy(), **controls}
        self.errors.append({k: np.abs(v - truth) for k, v in preds.items()})
        self.stop = start + h
        return len(controls)

    def decide(self, h: int) -> tuple[dict[str, Any], np.ndarray | None]:
        row: dict[str, Any] = {
            "entity_index": self.position,
            "column": self.name,
            "period": self.period,
            "blocks": len(self.errors),
            "selected": _BASE,
            "scores": {},
            "wins": {},
            "reason": "insufficient_history"
            if len(self.frame) < _INITIAL + _BLOCKS * h
            else "incomplete_replay",
        }
        if len(self.errors) != _BLOCKS:
            return row, None
        losses = {
            k: np.stack([e[k] for e in self.errors])
            for k in self.errors[0]
            if all(k in e for e in self.errors)
        }
        if not all(np.isfinite(v).all() for v in losses.values()):
            raise ValueError(
                "Non-finite validation loss. Check the scale of the series."
            )
        scores = {k: float(v.mean()) for k, v in losses.items()}
        baseline = losses[_BASE].mean(axis=1)
        wins = {k: int((v.mean(axis=1) < baseline).sum()) for k, v in losses.items()}
        row.update(scores=scores, wins=wins, reason="retained")
        eligible = [
            k for k in scores if scores[k] < 0.95 * scores[_BASE] and wins[k] >= 4
        ]
        if not eligible:
            return row, None
        chosen = min(eligible, key=scores.__getitem__)
        row.update(selected=chosen, reason="lower_error")
        x = self.frame[self.name].cast(pl.Float64).to_numpy()
        mean = _controls(x, h, self.period)[chosen]
        # With six trials the conservative finite-sample 80% order statistic
        # is the largest error at each step. These are descriptive ranges.
        width = losses[chosen].max(axis=0)
        return row, np.column_stack((mean, mean - width, mean + width))


def _vintage(
    data: Any, p: Prepared, history: pl.DataFrame, at: pl.Series
) -> pl.DataFrame:
    ent, tim = p.entity, p.time
    if p.available_at:
        # A filter on the final snapshot would silently drop overwritten rows.
        vintage = prepare(
            data,
            task="forecast",
            time=tim,
            entity=None if p.synthetic_entity else ent,
            as_of=at,
            available_at=p.available_at,
            columns=p.columns,
        ).frame
    else:
        vintage = history.filter(pl.col(tim) <= pl.lit(at).first())
    return vintage.filter(pl.len().over(ent) >= 4)


def _groups(frame: pl.DataFrame, ent: str) -> dict[Any, pl.DataFrame]:
    return {
        f[ent].to_physical()[0]: f for f in frame.partition_by(ent, maintain_order=True)
    }


def _evaluate(
    data: Any, p: Prepared, h: int, season: int, work: Counter[str], digest: Any
) -> list[_Trial]:
    from nogpu import pyra

    ent, tim = p.entity, p.time
    index = {v: i for i, v in enumerate(p.frame[ent].unique().sort().to_physical())}
    trials: list[_Trial] = []
    for ending, history in _origin_histories(data, p):
        work["fits"] += len(p.columns)
        work["rows"] += len(history) * len(p.columns)
        by_id = _groups(history.join(ending.select(ent), on=ent, how="semi"), ent)
        schedule: dict[Any, tuple[pl.Series, list[Any]]] = {}
        current: dict[tuple[Any, str], _Trial] = {}
        for key, frame in by_id.items():
            for name in p.columns:
                current[key, name] = _Trial(index[key], name, frame)
            if len(frame) < _INITIAL + _BLOCKS * h:
                continue
            for block in range(_BLOCKS, 0, -1):
                at = frame[tim].slice(len(frame) - block * h - 1, 1)
                schedule.setdefault(at.to_physical()[0], (at, []))[1].append(key)
        for _, (at, keys) in sorted(schedule.items()):
            try:
                past = _vintage(data, p, history, at)
            except ValueError as exc:
                if "No rows are visible" not in str(exc):
                    raise
                continue
            if past.is_empty():
                continue
            digest.update(_digest(past.select([ent, tim, *p.columns])).encode())
            groups = _groups(past, ent)
            # Never lend a peer from a later event to a delayed series.
            latest = past[tim].to_physical().max()
            valid = [
                k
                for k in keys
                if k in groups and groups[k][tim].to_physical()[-1] == latest
            ]
            if not valid:
                continue
            for name in p.columns:
                if not past[name].is_finite().fill_null(False).all():
                    continue
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="PyraForecast: with a single entity"
                    )
                    forecasts = pyra.forecast(
                        past,
                        horizon=h,
                        season=season,
                        column=name,
                        entity=ent,
                        time=tim,
                    )
                work["fits"] += 1
                work["rows"] += len(past)
                predicted = _groups(forecasts, ent)
                for key in valid:
                    work["controls"] += current[key, name].observe(
                        groups[key], predicted[key], tim, h, season
                    )
        trials.extend(current.values())
    return trials


@billed("AdaptiveForecast")
def choose_forecast(
    data: Any, *, options: dict[str, Any], run: bool
) -> tuple[dict[str, Any], pl.DataFrame | None]:
    """Compare native forecasts with simple controls on complete earlier blocks."""
    keys = options.copy()
    h, season = keys.pop("horizon", 1), keys.pop("season", 1)
    live = keys.pop("live", False)
    column = keys.pop("column", None)
    if column is not None:
        if not isinstance(column, str) or keys.get("columns") is not None:
            raise ValueError(
                "Use column='name' for one target or columns= for several."
            )
        keys["columns"] = column
    if any(type(n) is not int or n < 1 for n in (h, season)):
        raise ValueError("horizon and season must be positive integers")
    p = prepare(data, task="forecast", **keys)
    _check_reports(p, live)
    note_size(p.frame.height, len(p.columns))
    if not all(p.frame[name].is_finite().fill_null(False).all() for name in p.columns):
        raise ValueError("Each series needs finite readings. Fill gaps first.")
    if p.frame.group_by(p.entity).len().filter(pl.col("len") < 4).height:
        raise ValueError("Every entity needs at least four readings.")
    work: Counter[str] = Counter(fits=0, matched=0, controls=0, rows=0)
    digest = hashlib.sha256()
    trials = _evaluate(data, p, h, season, work, digest)
    trials.sort(key=lambda t: (p.columns.index(t.name), t.position))
    native = _forecast_origins(data, p, h, season) if run else None
    columns = ["mean", "lower", "upper"]
    estimates = native.select(columns).to_numpy().copy() if native is not None else None
    decisions = []
    for i, trial in enumerate(trials):
        row, alternative = trial.decide(h)
        work["matched"] += len(trial.errors) * h
        if estimates is not None and alternative is not None:
            estimates[i * h : (i + 1) * h] = alternative
        decisions.append(row)
    counts = Counter(d["selected"] for d in decisions)
    selected = next(iter(counts)) if len(counts) == 1 else "mixed"
    result = None
    if native is not None and estimates is not None:
        result = _visible(
            native.with_columns(
                pl.Series(name, estimates[:, j]) for j, name in enumerate(columns)
            ),
            p,
        )
    summary = {
        "task": "forecast",
        "policy": "adaptive",
        "selected": selected,
        "reason": "A control needs over 5% lower MAE and wins on at least four of six earlier blocks. Otherwise keep forecast_a.",
        "counts": dict(counts),
        "metric": "mae",
        "scores": decisions,
        "work": dict(work),
        "vintages": digest.hexdigest(),
    }
    return summary, result
