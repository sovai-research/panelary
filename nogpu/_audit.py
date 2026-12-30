"""Local decision checks. No remote models, storage or network access."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from math import isfinite
from typing import Any

from ._plan import differences, sign


def _instant(value: Any) -> float | tuple[datetime, int]:
    if isinstance(value, str):
        fraction = re.search(r"[.,](\d+)", value)
        digits = fraction.group(1) if fraction else ""
        if len(digits) > 9:
            raise ValueError("Clock precision cannot exceed nanoseconds")
        if fraction:
            value = (
                value[: fraction.start()]
                + "."
                + digits.ljust(6, "0")[:6]
                + value[fraction.end() :]
            )
        return datetime.fromisoformat(value.replace("Z", "+00:00")), int(
            digits.ljust(9, "0")[6:]
        )
    if (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and isfinite(value)
    ):
        return value
    raise ValueError("Set as_of on each step, using a single time scale")


def check_workflow(*steps: dict[str, Any]) -> None:
    """Validate the time boundaries of a proposed sequence before fitting.

    Parameters
    ----------
    *steps
        Plans in dependency order. Every upstream step must be a live,
        trailing transformation. The final step consumes that history.
        Use a common clock, with an explicit cutoff for each step.

    Raises
    ------
    ValueError
        If the chain would mix decision times, use a snapshot as a trailing
        transform, or feed a retrospective result into a live decision.

    Notes
    -----
    Checks declared dependencies only. It cannot detect undeclared columns
    or verify the true publication times of an external data source.
    """
    from .ng import models

    if len(steps) < 2:
        raise ValueError("Pass an upstream and a downstream plan")
    registry = models()
    previous = None
    for i, plan in enumerate(steps):
        task = plan["task"]
        label = f"Step {i + 1} ({task})"
        digest = sign(plan)
        if digest != plan.get("signature") or task not in registry:
            raise ValueError(f"{label} has changed. Recompile it.")
        scope = registry[task]["scope"]
        if scope == "retrospective":
            raise ValueError(f"{label} reads later rows. Use monitor for live alerts.")
        if i + 1 < len(steps) and (
            scope != "history" or not plan["options"].get("live")
        ):
            raise ValueError(f"{label} needs a trailing transform with live=True")
        current = _instant(plan["options"].get("as_of"))
        if previous is not None:
            if isinstance(previous, tuple) and isinstance(current, tuple):
                if (previous[0].tzinfo is None) != (current[0].tzinfo is None):
                    raise ValueError(f"{label} uses an incompatible time zone")
                late = previous > current
            elif not isinstance(previous, tuple) and not isinstance(current, tuple):
                late = previous > current
            else:
                raise ValueError(f"{label} uses an incompatible clock")
            if late:
                raise ValueError(f"{label} uses an input from after its cutoff")
        previous = current


def trace(data: Any, *, task: str, **options: Any) -> dict[str, Any]:
    """Run a decision and record comparable signatures of its stages.

    Parameters
    ----------
    data, task, **options
        As for ng.plan. Use exactly the same settings for both traces.

    Returns
    -------
    dict
        JSON-safe decision with a digest of the ordered output, including
        forecast intervals. Keep summaries and records on your own machine.
    """
    from .ng import run

    result, decision = run(data, task=task, **options)
    if isinstance(result, list):
        payload = json.dumps(result, ensure_ascii=False)
    else:
        payload = str(result.schema) + result.write_json()
    return {"plan": decision, "output": hashlib.sha256(payload.encode()).hexdigest()}


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Locate the earliest changed stage between two saved traces.

    Parameters
    ----------
    before, after
        JSON records from ng.trace.

    Returns
    -------
    dict
        First differing stage and all differing fields. A change is a cue to
        inspect that stage, not proof of an improvement or regression.
    """
    a, b = before["plan"], after["plan"]
    stages = {
        "settings": ("task", "options"),
        "input": ("input", "values", "training", "query", "origins"),
        "selection": ("selection",),
        "environment": ("versions",),
    }
    changes: dict[str, list[str]] = {}
    for name, keys in stages.items():
        fields = [
            field for key in keys for field in differences(a.get(key), b.get(key), key)
        ]
        if fields:
            changes[name] = fields
    if before["output"] != after["output"]:
        changes["output"] = ["output"]
    return {"first": next(iter(changes), None), "changes": changes}


def audit(data: Any, altered: Any, *, task: str, as_of: Any, **options: Any) -> None:
    """Fail if altering a future changes an earlier decision.

    Parameters
    ----------
    data, altered
        Original observations and a copy with later observations or revisions changed.
    task, as_of, **options
        A task with a common, explicit cutoff and the same settings for both runs.

    Raises
    ------
    ValueError
        If the visible observations, plan or predictions differ.
    """
    if as_of is None:
        raise ValueError("An audit requires an explicit as_of cutoff")
    original = trace(data, task=task, as_of=as_of, **options)
    other = trace(altered, task=task, as_of=as_of, **options)
    diff = compare(original, other)
    if diff["first"]:
        raise ValueError(f"First difference in {diff['first']}: {diff['changes']}")
