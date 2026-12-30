"""Adaptive imputation using earlier artificial outages of the same age."""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ._inputs import prepare
from ._internal._meter import billed, note_size
from ._stream import _fill
from ._temporal import _visible
from .pyra._frame import values
from .pyra._impute._model import READINGS, PyraImpute, check_warmup

_METHODS = ("impute_a", "last", "weighted")  # Preference order on ties.
_WINDOW = 96
_MIN_TRIALS = 4
_MAX_TRIALS = 32
_BLOCK = 12
_OUTAGE = 4


@dataclass
class _Audit:
    """Aggregate only after choosing separately for each channel."""

    fits: int = 0
    trials: int = 0
    errors: np.ndarray = field(default_factory=lambda: np.zeros(len(_METHODS)))
    counts: Counter[str] = field(default_factory=Counter)
    reasons: Counter[str] = field(default_factory=Counter)

    def report(self) -> dict[str, Any]:
        chosen = [name for name in _METHODS if self.counts[name]]
        skipped = self.reasons["warmup"] + self.reasons["unlearned"]
        fallback = self.reasons["too_few_trials"] + self.reasons["no_recent_reading"]
        if not chosen:
            selected = "abstain"
            reason = "No eligible gaps." if skipped else "No missing readings."
        else:
            selected = chosen[0] if len(chosen) == 1 else "mixed"
            reason = (
                f"Lowest earlier MAE at the same gap age for "
                f"{self.reasons['lowest_mae']} fills. Used impute_a for "
                f"{fallback} fills without enough comparable history."
            )
        return {
            "task": "impute",
            "policy": "adaptive",
            "selected": selected,
            "reason": reason,
            "counts": {name: self.counts[name] for name in _METHODS}
            | {"abstain": skipped},
            "reasons": dict(self.reasons),
            "fallbacks": fallback,
            "metric": "masked_mae",
            "scores": {
                name: float(total / self.trials) if self.trials else None
                for name, total in zip(_METHODS, self.errors, strict=True)
            },
            "work": {
                "fits": self.fits,
                "matched": self.trials,
                # Count predictions used in comparisons and requested fills,
                # including planned fills when no output frame was requested.
                "controls": 2 * self.trials
                + self.counts["last"]
                + self.counts["weighted"],
            },
        }


def _mask(x: np.ndarray, warmup: int) -> np.ndarray:
    """Hide a contiguous run per block, leaving each block's edges unmasked."""
    masked = x.copy()
    rows = np.arange(len(x) - warmup)
    shape = ((len(rows) + _BLOCK - 1) // _BLOCK, x.shape[1])
    # Generate in row order for *all* channels. Choosing columns with a future
    # gap here would change the earlier evidence available to their neighbours.
    starts = np.random.default_rng(0).integers(1, _BLOCK - _OUTAGE, size=shape)
    offset = rows[:, None] % _BLOCK - starts[rows // _BLOCK]
    masked[warmup:][(offset >= 0) & (offset < _OUTAGE)] = np.nan
    return masked


def _ages(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Age since the last genuine reading, zero for an unavailable control."""
    previous = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x)), -1))
    age = rows - previous[rows]
    return np.where((previous[rows] >= 0) & (age <= _WINDOW), age, 0)


def _channel(
    x: np.ndarray,
    masked: np.ndarray,
    replay: np.ndarray,
    warmup: int,
    out: np.ndarray | None,
    audit: _Audit,
) -> None:
    """Choose using strictly earlier matched errors. Never feed a fill back."""
    gaps = np.flatnonzero(np.isnan(x[warmup:])) + warmup
    if not gaps.size:
        return
    age = _ages(x, gaps)
    audit.reasons["no_recent_reading"] += int((age == 0).sum())
    choice = np.zeros(len(gaps), dtype=int)
    stop = gaps[-1]
    probes = np.flatnonzero(np.isfinite(x[:stop]) & np.isnan(masked[:stop]))
    seen_age = _ages(masked, probes)
    if probes.size:
        # The same hidden stream supplies all candidate inputs. Even the last
        # reading for a control must exclude the whole artificial outage.
        weighted = _fill(masked[:stop], _WINDOW, None, "weighted")
        for group in range(1, _OUTAGE + 1):
            targets = np.flatnonzero(np.minimum(age, _OUTAGE) == group)
            if not targets.size:
                continue
            eligible = (np.minimum(seen_age, _OUTAGE) == group) & (
                probes < gaps[targets[-1]]
            )
            at = probes[eligible]
            guesses = np.column_stack(
                (replay[at - warmup], masked[at - seen_age[eligible]], weighted[at])
            )
            errors = np.abs(guesses - x[at, None])
            audit.trials += len(at)
            audit.errors += errors.sum(axis=0)
            if not np.isfinite(audit.errors).all():
                raise ValueError("Non-finite imputation error. Rescale the readings.")
            # Search the time of each gap, never its end or the end of the data.
            for target, n in zip(
                targets, np.searchsorted(at, gaps[targets]), strict=True
            ):
                if n >= _MIN_TRIALS:
                    losses = errors[max(0, n - _MAX_TRIALS) : n].mean(axis=0)
                    choice[target] = np.argmin(losses)
                    audit.reasons["lowest_mae"] += 1
    for i, method in enumerate(_METHODS):
        audit.counts[method] += int((choice == i).sum())
    if out is not None:
        last = choice == 1
        out[gaps[last]] = x[gaps[last] - age[last]]
        if (choice == 2).any():
            rows = gaps[choice == 2]
            out[rows] = _fill(x, _WINDOW, None, "weighted")[rows]


@billed("AdaptiveImpute")
def choose_gaps(
    data: Any, *, options: dict[str, Any], run: bool
) -> tuple[dict[str, Any], pl.DataFrame | None]:
    """Compare PyraImpute and two history controls on prior artificial outages.

    Parameters
    ----------
    data
        Series, matrix or panel accepted by impute_a.
    options
        Keyword arguments for impute_a. The stream clock always applies.
    run
        Also fill the original gaps if true.

    Returns
    -------
    tuple
        Aggregate decision report and optional filled frame. Scores pool each
        matched hidden reading once for reporting only.

    Raises
    ------
    ValueError
        For invalid data, unsupported options or an insufficient warm-up.

    Leak-safety
    -----------
    Keep only versions released by their own event, then fit once per entity
    on a fixed warm-up. Replay hidden readings separately from real gaps. A
    decision sees at most 32 earlier trials for that entity, column and gap
    age (one, two, three or four or more steps). With fewer than four trials
    or no reading within 96 rows use impute_a. Unlearned gaps stay missing.
    """
    kwargs = options.copy()
    model = PyraImpute(
        kwargs.pop("preset", "fast"), season=kwargs.pop("season", (24, 168))
    )
    warmup = check_warmup(kwargs.pop("warmup", None), model.preset)
    kwargs.pop("live", None)  # The event-time filter applies in both modes.
    p = prepare(data, task="stream", **kwargs)
    note_size(p.frame.height, len(p.columns))
    x = values(p.frame, p.columns)
    if np.isinf(x).any():
        raise ValueError("Infinite reading. Mark missing values with null or NaN.")
    out = x.copy() if run else None
    audit = _Audit()
    sizes = p.frame.group_by(p.entity, maintain_order=True).len()["len"].to_list()
    short = unlearned = hi = 0
    for size in sizes:
        lo, hi = hi, hi + size
        group = x[lo:hi]
        missing = np.isnan(group)
        audit.reasons["warmup"] += int(missing[:warmup].sum())
        if size <= warmup:
            short += bool(missing.any())
            continue
        if not missing[warmup:].any():
            continue
        model._fit(group[:warmup])
        audit.fits += 1
        unsupported = missing[warmup:, ~model.modelled_]
        unlearned += int(unsupported.any(axis=0).sum())
        audit.reasons["unlearned"] += int(unsupported.sum())
        needed = missing[warmup:] & model.modelled_
        if not needed.any():
            continue
        # Trailing observations after the last decision need no predictions.
        end = warmup + 1 + np.flatnonzero(needed.any(axis=1))[-1]
        group = group[:end]
        masked = _mask(group, warmup)
        replay = model.readout(masked[warmup:])
        if out is not None:
            out[lo + warmup : lo + end] = model.readout(group[warmup:])
        for j in np.flatnonzero(needed.any(axis=0)):
            _channel(
                group[:, j],
                masked[:, j],
                replay[:, j],
                warmup,
                out[lo : lo + end, j] if out is not None else None,
                audit,
            )
    if short and max(sizes) <= warmup:
        raise ValueError(
            f"The first {warmup} rows of each entity are the warm-up, so no gap "
            "can be filled. Pass a smaller warmup."
        )
    if short or unlearned:
        warnings.warn(
            f"Some gaps stay empty: {short} entities with gaps have no more than the "
            f"{warmup} warm-up rows, and {unlearned} columns (counted per entity) have "
            f"fewer than {READINGS} readings, or only one value, in the warm-up.",
            UserWarning,
            stacklevel=3,
        )
    audit.reasons["too_few_trials"] = (
        sum(audit.counts.values())
        - audit.reasons["lowest_mae"]
        - audit.reasons["no_recent_reading"]
    )
    if out is None:
        return audit.report(), None
    filled = []
    for index, name in enumerate(p.columns):
        old = p.frame[name]
        dtype = pl.Float32 if old.dtype == pl.Float32 else pl.Float64
        keep = np.isnan(x[:, index]) & np.isfinite(out[:, index])
        new = pl.Series(name, out[:, index]).cast(dtype)
        filled.append(new.zip_with(pl.Series(keep), old.cast(dtype)))
    return audit.report(), _visible(p.frame.with_columns(filled), p)
