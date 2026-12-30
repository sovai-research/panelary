"""CPU models and local selection. Each automatic call uses the installed policy."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any, ParamSpec, TypeVar

from ._audit import audit as audit
from ._audit import check_workflow as check_workflow
from ._audit import compare as compare
from ._audit import trace as trace
from ._calibrate import calibrate_forecast as calibrate_forecast
from ._grouped import grouped_leaves as grouped_leaves
from ._history import history_features as history_features
from ._inputs import inspect as inspect
from ._internal._receipt import receipt as receipt
from ._lags import fit_lags as fit_lags
from ._profile import profile as profile
from ._stream import fill_history as fill_history
from ._stream import score_trajectory as score_trajectory
from ._tabular import cluster_a, predict_a, reduce_a, select_a
from ._tabular import features as features
from ._temporal import change_a, detect_a, forecast_a, impute_a, monitor_a
from ._text import text_features as text_features
from ._text import token_head as token_head

_P = ParamSpec("_P")
_R = TypeVar("_R")

# Explicit bindings make accidental promotion, network lookup and dynamic imports
# impossible. Keep a separate entry for each task, including retrospective ones.
_MODELS: dict[str, tuple[Callable[..., Any], str, str, str | None]] = {
    "forecast": (forecast_a, "PyraForecast", "origin", None),
    "impute": (impute_a, "PyraImpute", "history", None),
    "cluster": (cluster_a, "PyraCluster", "snapshot", "pyra"),
    "detect": (detect_a, "PyraDetect", "retrospective", None),
    "predict": (predict_a, "PyraBoost", "training", "pyraboost"),
    "reduce": (reduce_a, "PyraMap", "snapshot", "pyra"),
    "select": (select_a, "PyraSelect", "training", None),
    "change": (change_a, "PyraChange", "retrospective", None),
    "monitor": (monitor_a, "PyraMonitor", "history", None),
}


_ADAPTIVE = frozenset({"forecast", "impute", "predict"})


def _resolve(task: str) -> tuple[Callable[..., Any], str, str, str | None]:
    if task not in _MODELS:
        raise ValueError(f"Choose a released task from {tuple(_MODELS)}")
    return _MODELS[task]


def models() -> dict[str, dict[str, Any]]:
    """Return a fresh, JSON-ready inventory of this release's actual defaults.

    Returns
    -------
    dict
        Task, pinned entry point, implementation, time scope and install extra.
    """
    return {
        task: {
            "call": function.__name__,
            "policies": ["fixed", "adaptive"] if task in _ADAPTIVE else ["fixed"],
            "model": model,
            "scope": scope,
            "extra": extra,
        }
        for task, (function, model, scope, extra) in _MODELS.items()
    }


def _automatic(task: str, prototype: Callable[_P, _R]) -> Callable[_P, _R]:
    @wraps(prototype)
    def call(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        function = _resolve(task)[0]
        if kwargs.get("policy", "fixed") == "fixed":
            return function(*args, **kwargs)
        from inspect import signature

        from ._plan import snapshot

        bound = signature(function).bind(*args, **kwargs)
        data = snapshot(bound.arguments["data"])
        options = dict(kwargs)
        options.pop("data", None)
        _policy(task, options)
        return _choose(task, data, options, run=True)[1]

    call.__name__ = call.__qualname__ = task
    call.__module__ = __name__
    call.__doc__ = f"Default for this release. Pin with ng.{prototype.__name__}.\n\n{prototype.__doc__}"
    return call


forecast = _automatic("forecast", forecast_a)
impute = _automatic("impute", impute_a)
cluster = _automatic("cluster", cluster_a)
detect = _automatic("detect", detect_a)
predict = _automatic("predict", predict_a)
reduce = _automatic("reduce", reduce_a)
select = _automatic("select", select_a)
change = _automatic("change", change_a)
monitor = _automatic("monitor", monitor_a)


def plan(data: Any, *, task: str, **options: Any) -> dict[str, Any]:
    """Resolve the input and model locally. Adaptive policies run historical trials.

    Parameters
    ----------
    data
        A snapshot or a table carrying event and publication times.
    task
        A task in ``ng.models()``.
    **options
        The arguments to the call. Use JSON settings and ISO dates. For
        prediction include unlabelled rows in data instead of new_data.

    Returns
    -------
    dict
        A reproducible decision including the visible input signature,
        model, package versions and settings. Keep this local. It contains
        column names and summary statistics. It is not an access control.
    """
    return _decision(data, task, options, run=False)[0]


def recommend(data: Any, *, task: str, **options: Any) -> dict[str, Any]:
    """Explain the choice and detected shape. Adaptive policies fit validation models.

    Parameters
    ----------
    data, task, **options
        As for ``ng.plan``.

    Returns
    -------
    dict
        The model choice, reason and detected kind. Adaptive policies also
        include matched validation results and expected work.
    """
    decision = plan(data, task=task, **options)
    return {**decision["selection"], "kind": decision["input"]["kind"]}


def execute(decision: dict[str, Any], data: Any) -> Any:
    """Recheck a saved decision and run the verified policy.

    Parameters
    ----------
    decision
        Output of ``ng.plan``, optionally round-tripped through JSON.
    data
        The same observations available at the decision cutoff.

    Returns
    -------
    DataFrame or list
        As for the underlying task.

    Raises
    ------
    ValueError
        When the decision, installed version or visible inputs have changed.
    """
    return _decision(
        data, decision["task"], decision["options"], run=True, expected=decision
    )[1]


def run(data: Any, *, task: str, **options: Any) -> tuple[Any, dict[str, Any]]:
    """Run once and return both output and the decision that produced it.

    Parameters
    ----------
    data, task, **options
        As for ng.plan. Use policy="adaptive" for historical comparisons.

    Returns
    -------
    tuple
        The ordinary model result and a replayable decision. The selection
        and fitted result share the same frozen input and validation trials.

    Examples
    --------
    >>> from nogpu import ng
    >>> _, decision = ng.run(list(range(48)), task="forecast", policy="adaptive")
    >>> decision["selection"]["work"]["matched"]
    6
    """
    decision, output = _decision(data, task, options, run=True)
    return output, decision


def _policy(task: str, options: dict[str, Any]) -> bool:
    policy = options.get("policy", "fixed")
    if task not in _ADAPTIVE and "policy" in options:
        raise ValueError(f"{task} has only its fixed model. Omit policy.")
    if policy not in ("fixed", "adaptive"):
        raise ValueError("policy must be 'fixed' or 'adaptive'")
    return policy == "adaptive"


def _choose(
    task: str, data: Any, options: dict[str, Any], *, run: bool
) -> tuple[dict[str, Any], Any]:
    kwargs = {k: v for k, v in options.items() if k != "policy"}
    if task == "forecast":
        from ._forecast_choice import choose_forecast

        return choose_forecast(data, options=kwargs, run=run)
    if task == "impute":
        from ._gap_choice import choose_gaps

        return choose_gaps(data, options=kwargs, run=run)
    if task == "predict":
        from ._predict_choice import choose_predict

        return choose_predict(data, options=kwargs, run=run)
    raise ValueError(f"No adaptive policy for {task}")


def _decision(
    data: Any,
    task: str,
    options: dict[str, Any],
    *,
    run: bool,
    expected: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any]:
    from ._plan import compile_plan, differences, execution_options, sign, snapshot

    entry = _resolve(task)
    adaptive = _policy(task, options)
    if (
        adaptive
        and expected is not None
        and sign(expected) != expected.get("signature")
    ):
        raise ValueError("Plan changed at signature")
    data = snapshot(data)
    decision = compile_plan(data, task, options, entry)
    settings = execution_options(task, decision["options"])
    result = None
    if adaptive:
        if expected is not None:
            # First reject changed inputs and environments before fitting.
            fields = [
                k
                for k in decision
                if k != "selection" and expected.get(k) != decision[k]
            ]
            if fields:
                raise ValueError("Plan changed at " + ", ".join(fields))
        evidence, result = _choose(task, data, settings, run=run)
        decision["selection"].update(
            evidence, call=task, model="adaptive", baseline=entry[0].__name__
        )
    decision["signature"] = sign(decision)
    if expected is not None:
        changed = differences(expected, decision)
        if changed:
            raise ValueError("Plan changed at " + ", ".join(changed))
    if run and not adaptive:
        result = entry[0](data, **settings)
    return decision, result
