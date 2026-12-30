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
        return function(*args, **kwargs)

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
    """Resolve the input and model locally before fitting, without downloading code.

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
    from ._plan import compile_plan

    return compile_plan(data, task, options, _resolve(task))


def recommend(data: Any, *, task: str, **options: Any) -> dict[str, Any]:
    """Explain the released choice and detected shape without fitting a model.

    Parameters
    ----------
    data, task, **options
        As for ``ng.plan``.

    Returns
    -------
    dict
        The model choice, reason and detected kind. Profiles do not alter
        the choice without independent evidence for a routing rule.
    """
    decision = plan(data, task=task, **options)
    return {**decision["selection"], "kind": decision["input"]["kind"]}


def execute(decision: dict[str, Any], data: Any) -> Any:
    """Recheck a saved decision and run its pinned implementation.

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
    from ._plan import differences, execution_options, snapshot

    data = snapshot(data)
    task, options = decision["task"], decision["options"]
    actual = plan(data, task=task, **options)
    changed = differences(decision, actual)
    if changed:
        raise ValueError("Plan changed at " + ", ".join(changed))
    return _resolve(task)[0](data, **execution_options(task, options))
