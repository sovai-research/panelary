"""Panelary: leak-safe, fast feature engineering and ML for panel data, built on Polars.

Panelary turns a long-format ``(entity, time, *features)`` panel into a first-class,
lazy, leak-safe object. It provides the :class:`PanelFrame` view, a leak-safe
sklearn-shaped :class:`Pipeline`, the ``.panel`` / ``.xs`` Polars expression and
frame namespaces, finance-grade cross-validation (:class:`PurgedKFold`,
:class:`CombinatorialPurgedCV`) and backtest-overfitting metrics
(:func:`deflated_sharpe_ratio`, :func:`probability_of_backtest_overfitting`).

Panelary is built on the foundations of `functime <https://github.com/functime-org/functime>`_
(Apache-2.0, actively maintained) and interoperates with functime and Nixtla rather
than replacing them. The project is Panelary, the distribution is ``panelary``,
and the import convention is ``import panelary as pn``.

Polars methods are registered on import. Numerical kernels, estimators and
optional dependencies load when their public names are first used.
"""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

# These imports install the Polars accessors and their feature descriptions.
from panelary import catch22, feature_extractors, leakage, namespaces, shape
from panelary.namespaces import ts as _ts
from panelary.registry import FeatureRegistry, FeatureSpec, register_feature, registry

#: Kept in step with ``[project] version`` in ``pyproject.toml``.
__version__ = "0.7.0"

# Load the three lightweight package initializers before binding the verbs.
# Otherwise a later `import panelary.select` replaces the callable on its parent.
for _name in ("select", "reduce", "cluster"):
    _importlib.import_module(f"panelary.{_name}")

from panelary._internal._verbs import (
    bubbles,
    causal,
    cluster,
    features,
    impute,
    reduce,
    regression,
    select,
)

__all__ = [
    "__version__",
    "namespaces",
    "FeatureRegistry",
    "FeatureSpec",
    "register_feature",
    "registry",
    "feature_extractors",
    "catch22",
    "leakage",
    "shape",
    "bubbles",
    "causal",
    "cluster",
    "features",
    "impute",
    "reduce",
    "regression",
    "select",
]

if _TYPE_CHECKING:
    from panelary import base as base
    from panelary import clean as clean
    from panelary import conformal as conformal
    from panelary import core as core
    from panelary import cross_validation as cross_validation
    from panelary import depend as depend
    from panelary import detect as detect
    from panelary import econ as econ
    from panelary import evaluation as evaluation
    from panelary import explain as explain
    from panelary import factor as factor
    from panelary import imputation as imputation
    from panelary import label as label
    from panelary import metrics as metrics
    from panelary import models as models
    from panelary import offsets as offsets
    from panelary import preprocessing as preprocessing
    from panelary import quality as quality
    from panelary import sample as sample
    from panelary import seasonality as seasonality
    from panelary import sizing as sizing
    from panelary import synth as synth
    from panelary import testing as testing
    from panelary import transform as transform
    from panelary import validation as validation
    from panelary import weights as weights
    from panelary._internal._receipt import receipt
    from panelary.core import (
        BusinessDays,
        CombinatorialPurgedCV,
        PanelEstimator,
        PanelFrame,
        PanelTransformer,
        Pipeline,
        PurgedKFold,
        as_panel,
        asof_join,
        deflated_sharpe_ratio,
        expanding_window_split,
        probability_of_backtest_overfitting,
        sliding_window_split,
    )
    from panelary.core.model_selection import CVReport, cross_validate, validate
    from panelary.feature_extractors import extract_features
    from panelary.imputation import CafeImputer
    from panelary.label import triple_barrier
    from panelary.preprocessing import cafe_impute
    from panelary.testing import assert_no_lookahead

# These exports remain available to star imports and tab completion.
_DEFERRED_EXPORTS = (
    "base",
    "clean",
    "conformal",
    "core",
    "cross_validation",
    "depend",
    "detect",
    "econ",
    "evaluation",
    "explain",
    "factor",
    "imputation",
    "label",
    "metrics",
    "models",
    "offsets",
    "preprocessing",
    "quality",
    "sample",
    "seasonality",
    "sizing",
    "synth",
    "testing",
    "transform",
    "validation",
    "weights",
)
_DEFERRED_SYMBOLS = {
    "BusinessDays": "core",
    "CombinatorialPurgedCV": "core",
    "PanelEstimator": "core",
    "PanelFrame": "core",
    "PanelTransformer": "core",
    "Pipeline": "core",
    "PurgedKFold": "core",
    "as_panel": "core",
    "asof_join": "core",
    "deflated_sharpe_ratio": "core",
    "expanding_window_split": "core",
    "probability_of_backtest_overfitting": "core",
    "sliding_window_split": "core",
    "CVReport": "core.model_selection",
    "cross_validate": "core.model_selection",
    "validate": "core.model_selection",
    "extract_features": "feature_extractors",
    "cafe_impute": "preprocessing",
    "CafeImputer": "imputation",
    "assert_no_lookahead": "testing",
    "receipt": "_internal._receipt",
    "triple_barrier": "label",
}
__all__ += [*_DEFERRED_EXPORTS, *_DEFERRED_SYMBOLS]

#: Submodules that are reachable as ``pn.<name>`` but are **not** imported
#: eagerly, because doing so would violate the light-core guarantee. Measured
#: cost of importing them at ``import panelary`` time:
#:
#:   forecasting  828 ms, pulls sklearn + scipy + pandas + lightgbm
#:   backtesting  imports forecasting._reduction, so it drags in all of the
#:                above (measured: it took the cold import from 80 ms to 779 ms)
#:   plotting     143 ms, pulls plotly
#:   llm          raises outright unless the `llm` extra is installed
#:   embed        ~5 ms, but it builds on `shape`'s windowing and projection
#:                modules, and `import panelary` promises to load no shape
#:                transform (tests/test_shape_leak_safety.py)
#:   covariance   numpy + polars only, but no caller needs it at import time
#:                and the cold-import budget is shared (plan
#:                `covariance-and-market-state.md` section 4.1)
#:   evolve       ~7-10 ms, and it registers its 52 operator FeatureSpecs,
#:                which a light `import panelary` has no reason to carry
#:   pyra         the Pyra models: numpy at import, SciPy or CatBoost when a
#:                model is used
#:
#: They resolve on first attribute access via the PEP 562 hook below, so
#: ``pn.forecasting`` works without making every ``import panelary``
#: pay for it. They are deliberately absent from ``__all__`` so that
#: ``from panelary import *`` cannot trigger a heavy or failing import.
_LAZY_SUBMODULES = (
    "forecasting",
    "llm",
    "plotting",
    "backtesting",
    "embed",
    "covariance",
    "evolve",
    "pyra",
)


def __getattr__(name: str):
    """Resolve and cache public names on first access (PEP 562)."""
    if name in _LAZY_SUBMODULES or name in _DEFERRED_EXPORTS:
        value = _importlib.import_module(f"panelary.{name}")
    elif name in _DEFERRED_SYMBOLS:
        module = _importlib.import_module(f"panelary.{_DEFERRED_SYMBOLS[name]}")
        value = getattr(module, name)
    else:
        raise AttributeError(f"module 'panelary' has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include the lazy submodules in tab-completion and ``dir()``."""
    return sorted(set(globals()) | set(_LAZY_SUBMODULES) | set(__all__))
