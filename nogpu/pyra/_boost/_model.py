"""PyraBoost: a starting estimate, CatBoost on what it missed, then history."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from numbers import Integral
from typing import Any

import numpy as np
import polars as pl

from nogpu._internal._meter import billed, note_size
from nogpu.core.panel_frame import PanelFrame
from nogpu.pyra._boost._calibration import ChangeCalibration
from nogpu.pyra._boost._confidence import (
    LocalEvidence,
    crossfit,
    eligible,
    inverse_temperature,
)
from nogpu.pyra._boost._cycle import Calendar, automatic_reason
from nogpu.pyra._boost._drivers import Drivers
from nogpu.pyra._boost._dynamics import Adaptive, Dynamics, bank
from nogpu.pyra._boost._effects import (
    Effects,
    Interactions,
    RefinedCurve,
    bounded,
    residual_weight,
)
from nogpu.pyra._boost._history import History, axes
from nogpu.pyra._boost._input import (
    encode,
    is_class_target,
    numbers,
    series,
    table,
)
from nogpu.pyra._boost._lags import LagForecast
from nogpu.pyra._boost._lazy import catboost, pd, special
from nogpu.pyra._boost._onestep import Autoregression
from nogpu.pyra._boost._smooth import (
    Adjustment,
    Surface,
    class_surface,
    tree_scales,
)
from nogpu.pyra._boost._start import ClassProjection, Offset, Relative
from nogpu.pyra._boost._trajectory import Combined, Shapes, Trajectory, Validated

_CHOICES = {
    "task": ("auto", "regression", "classification"),
    "engine": ("auto", "catboost"),
    "offset": ("auto", "ridge", "stable", "guarded", "range", "none"),
    "stabilize": (
        "auto",
        "none",
        "discount",
        "pooled",
        "paired",
        "autoregressive",
        "balanced",
        "recent",
        "lags",
        "calendar",
        "calendar_only",
        "robust_calendar",
        "drivers",
        "drivers_only",
        "adaptive",
        "trajectory",
    ),
    "smoothing": ("auto", "uniform", "shrink", "weighted", "adaptive", "none"),
    "combination": ("tables", "decay", "panels", "auto", "validated", "none"),
    "refinement": ("analytic", "none"),
    "confidence": ("auto", "single", "none"),
    "locality": ("auto", "none"),
}
_DRIVERS = ("drivers", "drivers_only")
_CALENDAR = ("calendar", "calendar_only", "robust_calendar")


@dataclass
class _Design:
    """The encoded table while its parts are being fitted."""

    x: Any
    y: np.ndarray
    kind: str
    cats: list[int]
    numeric: list[int]
    sparse_counts: bool
    options: dict[str, Any] = field(default_factory=dict)
    category_mode: str = "none"
    schedule: str = ""
    depth: int = 0
    trees: int = 0
    rate: float = 0.0
    #: Whether extra smooth fits may add to the trees.
    smooth: bool = False
    #: Raw class scores for rows that the scoring tree never saw.
    holdout: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.x)

    @property
    def d(self) -> int:
        return int(self.x.shape[1])

    @property
    def cls(self) -> bool:
        return self.kind != "regression"


class PyraBoost:
    """Predict a number or a class from a table, or from a panel with late outcomes.

    One ``fit`` does up to three things. It learns a starting estimate, usually a
    penalized linear trend. It trains CatBoost on the CPU to correct what that
    estimate missed. Then it looks for more: on small tables, a smooth curve,
    bends and products of columns; on a panel, each entity's own released history.
    Every extra has a rule that can leave it out, and ``info_`` lists what was used.

    **A table**: ``fit(X, y)`` with NumPy, pandas or polars data. **A panel**:
    ``fit(panel, features=[...], target=..., known_at=..., as_of=...)``. The
    target is an outcome that arrives after the decision, ``known_at`` names the
    column that says when, and ``as_of`` is the cutoff. Compare the result with
    plain CatBoost and with the last known value on your own earlier decisions.

    Parameters
    ----------
    task : {"auto", "regression", "classification"}, default "auto"
        ``"auto"`` reads text, booleans, categories and a small set of whole
        numbers as classes. Set it for counts, ratings and rounded amounts.
    iterations, depth, learning_rate : optional
        CatBoost settings. None picks them from the size and the kind of the
        data. Setting any of the three turns off the extra fits, which are tuned
        to the automatic settings.
    offset : str, default "auto"
        The starting estimate. ``"ridge"`` is the plain linear trend and
        ``"none"`` the mean. For ordinary regression, ``"stable"`` limits large
        opposing slopes, ``"guarded"`` does so only when the errors warrant it,
        and ``"range"`` drops a trend that changes when the ends of a column are
        removed.
    stabilize : str, default "auto"
        How a panel regression uses released history beside the trees.

        - ``"auto"`` tries ``"paired"``, then the calendar and ``"recent"``, and
          uses none of them when the panel does not qualify.
        - ``"none"`` keeps only the history columns that the trees see.
        - ``"paired"``, ``"autoregressive"``, ``"balanced"``: pooled forecasts of
          the next reading, for outcomes known at the next decision.
        - ``"recent"``, ``"lags"``: pooled changes, for outcomes that arrive two
          steps later. ``"recent"`` uses the last five errors of an entity.
        - ``"calendar"``, ``"robust_calendar"``, ``"calendar_only"``: also the
          usual change at this point of a cycle. The last one trains no trees.
        - ``"drivers"``, ``"drivers_only"`` pool a weekly regression across
          entities using two readings of each external predictor. The first
          also fits a short CatBoost model. Both require two-step outcomes.
        - ``"discount"``, ``"pooled"``: keep only the share of a forecast change
          that proved right on later dates, for all entities or for each one.
        - ``"adaptive"``, ``"trajectory"``: replace CatBoost by small models of
          the change in each entity's own units.
    confidence : {"auto", "single", "none"}, default "auto"
        ``"auto"`` trains three more classifiers on ordinary tables to set how
        sure the probabilities are. ``"single"`` skips them. ``"none"`` also
        leaves out the pull toward the class shares on small binary tables.
    locality : {"auto", "none"}, default "auto"
        Whether a numeric classification may use the nearest training rows. The
        model then stores a standardized copy of those rows.
    engine : {"auto", "catboost"}, default "auto"
        ``"catboost"`` keeps the starting estimate, the trees and the smooth
        surface, and leaves out the additive terms and automatic history models.
    smoothing : str, default "auto"
        The smooth surface on tables of up to 1,024 rows. ``"uniform"`` gives
        every column equal weight, as ``"auto"`` does. ``"shrink"`` and
        ``"weighted"`` use the importances of the trees. ``"adaptive"`` scales the
        smooth correction by the training path. ``"none"`` leaves it out.
    combination : str, default "tables"
        ``"tables"`` allows the additive terms on ordinary tables, and
        ``"decay"`` gives them less weight as rows increase. ``"panels"`` weighs
        twelve forecasts of the next change on a dated regression, ``"auto"``
        does both, and ``"validated"`` weighs the last value, the plain model and
        those changes. ``"none"`` allows neither.
    refinement : {"analytic", "none"}, default "analytic"
        Whether an ordinary regression may add products of two columns.
    seed : int, default 0
        Seed for CatBoost and for the folds.
    threads : int, default 1
        CPU threads for CatBoost.

    Attributes
    ----------
    info_ : dict
        What the fit chose. ``task``, ``backend``, ``iterations`` and
        ``schedule`` describe the trees, ``effective_stabilize`` the history
        model that a panel received.
    classes_ : numpy.ndarray
        The classes in the order of the columns of :meth:`predict_proba`.
    feature_names_ : tuple
        The columns the trees were trained on.

    Notes
    -----
    **Leak-safety.** On a panel the model is point in time. A fit uses only rows
    decided before ``as_of`` whose outcome was released by ``as_of``. Later rows
    and pending outcomes are dropped before any type, category or statistic is
    read, so adding or changing them never moves a prediction. The history of an
    entity follows the same release clock at every row, and a model refuses to
    predict before its cutoff. Refit to take in new outcomes. Two things cannot be
    checked for you: whether ``known_at`` is true, and whether a feature already
    contains later information. Pass ``available_at`` to have the second checked
    against a date.

    On a table there is no clock. Rows are treated as exchangeable, and the extra
    fits hold out random rows. If time matters, use the panel interface, or split
    by date yourself.

    Examples
    --------
    >>> import numpy as np
    >>> from nogpu.pyra import PyraBoost
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(300, 3))
    >>> y = 2 * X[:, 0] + abs(X[:, 1])
    >>> model = PyraBoost().fit(X[:250], y[:250])
    >>> model.predict(X[250:]).shape
    (50,)
    >>> model.info_["task"], model.info_["backend"]
    ('regression', 'CatBoost CPU')

    A panel of shops. Tomorrow's orders are the target, reported one day later:

    >>> import polars as pl
    >>> shop, day = np.repeat(np.arange(5), 60), np.tile(np.arange(60), 5)
    >>> orders = 20 + shop + 5 * (day % 7 == 0) + rng.normal(size=300)
    >>> sales = pl.DataFrame({"shop": shop, "day": day, "orders": orders})
    >>> sales = sales.with_columns(
    ...     tomorrow=pl.col("orders").shift(-1).over("shop"), known=pl.col("day") + 1
    ... )
    >>> model = PyraBoost().fit(
    ...     sales, entity="shop", time="day", features=["orders"],
    ...     target="tomorrow", known_at="known", as_of=50,
    ... )
    >>> model.predict(sales.filter(pl.col("day") == 50)).shape
    (5,)
    """

    info_: dict[str, Any]
    classes_: np.ndarray
    panel_: History | None

    def __init__(
        self,
        task: str = "auto",
        *,
        iterations: int | None = None,
        depth: int | None = None,
        learning_rate: float | None = None,
        offset: str = "auto",
        stabilize: str = "auto",
        confidence: str = "auto",
        locality: str = "auto",
        engine: str = "auto",
        smoothing: str = "auto",
        combination: str = "tables",
        refinement: str = "analytic",
        seed: int = 0,
        threads: int = 1,
    ) -> None:
        self.task = task
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.offset = offset
        self.stabilize = stabilize
        self.confidence = confidence
        self.locality = locality
        self.engine = engine
        self.smoothing = smoothing
        self.combination = combination
        self.refinement = refinement
        self.seed = seed
        self.threads = threads

    @billed("PyraBoost.fit")
    def fit(
        self,
        X: Any,
        y: Any = None,
        *,
        features: Sequence[Any] | None = None,
        target: Any = None,
        known_at: Any = None,
        as_of: Any = None,
        entity: str | None = None,
        time: str | None = None,
        available_at: Any = None,
        categorical: Sequence[Any] | None = None,
        anchor: Any = None,
        lag_features: dict[int, Any] | None = None,
        driver_pairs: dict[Any, Any] | None = None,
    ) -> PyraBoost:
        """Fit on a table and a target, or on a panel and a cutoff.

        Parameters
        ----------
        X : array, pandas or polars frame, or PanelFrame
            The feature table, or the long panel with all its columns.
        y : array, optional
            The target of a table. On a panel, name it with ``target`` instead.
        features : list of str
            Panel only. The columns to learn from, as they were known on each
            date.
        target : str
            Panel only. The column with the outcome. A pending outcome may be
            missing, or simply not released yet.
        known_at : str
            Panel only. The column that says when each outcome became known. It
            must be later than the decision.
        as_of : date or number
            Panel only. The cutoff. The fit uses rows decided before it whose
            outcome was known by it.
        entity, time : str, optional
            Panel only. The key columns. A :class:`~nogpu.PanelFrame` brings
            its own.
        available_at : str, optional
            Panel only. The column with the latest release date among the features
            of a row. A row that was not ready by its decision is an error.
        categorical : list, optional
            All categorical columns. By default the ones that are not numeric.
        anchor : str or int, optional
            Regression only. A numeric feature whose value is subtracted from the
            target and added back to the prediction, to learn a change.
        lag_features : dict, optional
            Panel only. ``{0: "current", 1: "previous"}`` states which features
            repeat earlier outcomes, for the lag and calendar modes. They are
            found automatically otherwise.
        driver_pairs : dict, optional
            Map earlier to later driver names, two steps apart. In driver
            modes the pairs are inferred if omitted. Alignment can be verified
            but the caller must ensure both values were known at decision time.

        Returns
        -------
        PyraBoost
            The fitted model.
        """
        self._reset()
        self._check_options()
        dated = isinstance(X, PanelFrame) or any(
            v is not None
            for v in (target, known_at, as_of, entity, time, available_at, features)
        )
        if dated:
            if y is not None:
                raise ValueError(
                    "Name the panel target with target=, never as a second array"
                )
            self.panel_ = History(
                X, features, target, known_at, as_of, entity, time, available_at
            )
            x, y = self.panel_.training(table(X, self.panel_.columns(training=True)))
        else:
            x = table(X)
            if isinstance(y, pl.Series):
                y = series(y).array
            elif isinstance(y, pd.Series) and not y.index.equals(x.index):
                raise ValueError("Feature and label indexes must match")
        note_size(*x.shape)
        y, kind = self._target(y, len(x))
        self._check_modes(kind, anchor, lag_features)
        if driver_pairs is not None and self.stabilize not in _DRIVERS:
            raise ValueError("Specify driver_pairs only with a driver mode")
        self.anchor_ = anchor
        self.correction_weight_ = 1.0
        self.calibration_dates_ = 0
        rows = x
        if self.panel_ is not None:
            x = rows[self.panel_.features]
        if categorical is None:
            categorical = [k for k in x if not pd.api.types.is_numeric_dtype(x[k])]
        self.categorical_ = tuple(categorical)
        unknown = [k for k in self.categorical_ if k not in x]
        if unknown:
            raise ValueError(f"Categorical columns that are not features: {unknown}")
        self.feature_names_ = tuple(x)
        notes: dict[str, str] = {}
        if self.panel_ is not None:
            if self._fit_history(rows, y, kind, lag_features, driver_pairs, notes):
                return self
            x = self.panel_.learn(rows, y, kind)
            if kind == "regression" and self.stabilize in ("discount", "pooled"):
                self.correction_weight_, self.calibration_dates_ = (
                    self.panel_.calibrate(self, rows, x, y, categorical)
                )
            self.feature_names_ = tuple(x)
        if self._fit_dynamics(rows, x, y, kind):
            return self
        design = self._design(x, y, kind)
        self._fit_trees(design)
        self._fit_extras(design)
        self.info_ = self._describe(design) | notes
        return self

    # ----- checks ---------------------------------------------------------------

    def _reset(self) -> None:
        for name in ("info_", "classes_"):
            self.__dict__.pop(name, None)
        self.panel_ = None
        self.autoregression_: Autoregression | None = None
        self.lag_forecast_: LagForecast | None = None
        self.drivers_: Drivers | None = None
        self.driver_codes_: Any = None
        self.calendar_: Calendar | None = None
        self.calendar_table_: PyraBoost | None = None
        self.adaptive_: Any = None
        self.model_: Any = None
        self.offset_: Any = None
        self.relative_: Relative | None = None
        self.members_: list[Any] = []
        self.local_: LocalEvidence | None = None
        self.surface_: Surface | None = None
        self.effects_: Effects | None = None
        self.effects_limit_: float | None = None
        self.effects_share_ = 1.0
        self.interactions_: Interactions | None = None
        self.adjustment_: Adjustment | None = None
        self.change_calibration_: ChangeCalibration | None = None
        self.inverse_temperature_ = self.margin_weight_ = 1.0
        self.log_odds_ = 0.0

    def _check_options(self) -> None:
        for name, choices in _CHOICES.items():
            value = getattr(self, name)
            if value not in choices:
                listed = ", ".join(repr(c) for c in choices)
                raise ValueError(f"Unknown {name} {value!r}. Available: {listed}")
        if self.engine != "auto" and self.stabilize in ("adaptive", "trajectory"):
            raise ValueError(
                f'stabilize="{self.stabilize}" brings its own trees. Use engine="auto"'
            )
        for name, lowest in (
            ("iterations", 1),
            ("depth", 1),
            ("threads", 1),
            ("seed", 0),
        ):
            value = getattr(self, name)
            if value is None and name in ("iterations", "depth"):
                continue
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or value < lowest
            ):
                raise ValueError(
                    f"{name} must be a whole number of at least {lowest}, got {value!r}"
                )
        if self.depth is not None and self.depth > 16:
            raise ValueError(f"depth must be at most 16, got {self.depth}")
        if self.learning_rate is not None and not self.learning_rate > 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )

    @property
    def _automatic_trees(self) -> bool:
        return self.iterations is self.depth is self.learning_rate is None

    @property
    def _defaults(self) -> bool:
        """Whether only task, confidence, locality, seed or threads were changed."""
        return (
            self.engine == self.offset == self.smoothing == "auto"
            and self.combination == "tables"
            and self.refinement == "analytic"
            and self._automatic_trees
        )

    def _target(self, y: Any, n: int) -> tuple[np.ndarray, str]:
        """The target as numbers or class codes, and the kind of problem."""
        if y is None:
            raise ValueError(
                "Pass a target: fit(X, y) for a table, or target=, known_at= and "
                "as_of= for a panel"
            )
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != n:
            raise ValueError(f"Need one target per row: {labels.shape} for {n} rows")
        if n < 2:
            raise ValueError("Need at least two rows")
        if pd.isna(labels).any():
            raise ValueError("The target has missing values. Drop those rows first.")
        if labels.dtype.kind in "fiu" and not np.isfinite(labels).all():
            raise ValueError("Nonfinite target")
        automatic = is_class_target(y, labels)
        if self.task == "classification" or (self.task == "auto" and automatic):
            self.task_ = "classification"
            self.classes_, codes = np.unique(labels, return_inverse=True)
            if len(self.classes_) < 2:
                raise ValueError("Classification requires two or more classes")
            return codes, "binary" if len(self.classes_) == 2 else "multiclass"
        self.task_ = "regression"
        out = labels.astype(float)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite target")
        return out, "regression"

    def _check_modes(self, kind: str, anchor: Any, lag_features: Any) -> None:
        dated_regression = self.panel_ is not None and kind == "regression"
        plain = self.panel_ is None and kind == "regression" and anchor is None
        if self.smoothing == "adaptive":
            if not plain:
                raise ValueError(
                    "Adaptive smoothing requires ordinary regression without an anchor"
                )
            if (
                self.engine != "auto"
                or self.offset != "auto"
                or self.combination != "tables"
                or self.refinement != "analytic"
            ):
                raise ValueError(
                    "Adaptive smoothing requires the default engine, offset, "
                    "combination and refinement"
                )
        if self.offset in ("stable", "guarded", "range") and not plain:
            raise ValueError(
                f"A {self.offset} offset requires ordinary regression without an anchor"
            )
        if self.stabilize in _DRIVERS and (
            self.offset != "auto"
            or self.smoothing != "auto"
            or self.refinement != "analytic"
            or self.combination != "tables"
        ):
            raise ValueError(
                "Driver modes require the standard offset, smoothing and combination"
            )
        lag_mode = self.stabilize in (*_CALENDAR, *_DRIVERS, "lags", "recent")
        if lag_features is not None and not lag_mode:
            raise ValueError(
                'Use stabilize="lags", "recent" or a calendar or driver mode to specify lag '
                "features"
            )
        if lag_mode and (not dated_regression or anchor is not None):
            raise ValueError(
                f'stabilize="{self.stabilize}" requires dated regression without an '
                "anchor"
            )
        if anchor is not None and (
            kind != "regression" or self.stabilize not in ("none", "auto")
        ):
            raise ValueError(
                'An anchor requires regression with stabilize="auto" or "none"'
            )
        history = (
            "autoregressive",
            "balanced",
            "paired",
            "adaptive",
            "trajectory",
        )
        if self.stabilize in history and not dated_regression:
            raise ValueError(f'stabilize="{self.stabilize}" requires dated regression')

    # ----- history beside the trees ---------------------------------------------

    def _fit_history(
        self,
        rows: Any,
        y: np.ndarray,
        kind: str,
        lag_features: dict[int, Any] | None,
        driver_pairs: dict[Any, Any] | None,
        notes: dict[str, str],
    ) -> bool:
        """Learn from released outcomes. True when a specialized model completes the fit."""
        assert self.panel_ is not None
        automatic = (
            self.stabilize == "auto"
            and kind == "regression"
            and self.anchor_ is None
            and self._defaults
        )
        self._automatic_history = automatic
        if automatic or self.stabilize in ("autoregressive", "balanced", "paired"):
            self.autoregression_ = Autoregression.learn(
                self.panel_,
                rows,
                y,
                balanced=self.stabilize == "balanced",
                choose=automatic or self.stabilize == "paired",
            )
        calendar = self.stabilize in _CALENDAR
        try_recent = automatic and self.autoregression_ is None
        driver_mode = self.stabilize in _DRIVERS
        if not (
            driver_mode
            or calendar
            or try_recent
            or self.stabilize in ("lags", "recent")
        ):
            return False
        lag, reason = LagForecast.learn(
            self.panel_,
            rows,
            y,
            self.categorical_,
            lag_features,
            recent=try_recent or self.stabilize != "lags",
        )
        self.lag_forecast_ = lag
        if reason is not None:
            notes["lag_fallback"] = reason
        if lag is None:
            if lag_features is not None:
                raise ValueError(f"Cannot apply specified lag features: {reason}")
            if driver_mode:
                raise ValueError(f"Driver modes need verified lags: {reason}")
            if calendar:
                raise ValueError(f"Calendar mode needs verified lags: {reason}")
            return False
        if driver_mode:
            if self.categorical_:
                raise ValueError("Driver modes require numeric features")
            self.drivers_, reason = Drivers.learn(
                self.panel_, rows, y, lag, driver_pairs
            )
            if self.drivers_ is None:
                raise ValueError(f"Cannot fit drivers: {reason}")
            self._fit_drivers(rows, y)
            return True
        cycle = (
            try_recent
            and 1 in lag.lags
            and max(lag.lags) + 2 in (12, 52)
            and not self.categorical_
        )
        if not calendar and not cycle:
            return False
        fallback = automatic_reason(self.panel_, rows, lag) if automatic else None
        robust = self.stabilize == "robust_calendar" or (automatic and fallback is None)
        self.calendar_, reason = Calendar.learn(
            self.panel_, rows, y, lag, robust=robust
        )
        if automatic and robust and self.calendar_ is None:
            fallback = reason
            self.calendar_, reason = Calendar.learn(self.panel_, rows, y, lag)
        if self.calendar_ is not None:
            self._fit_calendar(rows, y)
            if fallback:
                self.info_["robust_fallback"] = fallback
            return True
        if calendar:
            raise ValueError(f"Cannot fit calendar mode: {reason}")
        if reason:
            notes["calendar_fallback"] = reason
        return False

    def _fit_drivers(self, rows: Any, y: np.ndarray) -> None:
        h, lag, model = self.panel_, self.lag_forecast_, self.drivers_
        assert h is not None and lag is not None and model is not None
        only = self.stabilize == "drivers_only"
        settings: dict[str, Any]
        if only:
            if self.engine != "auto" or not self._automatic_trees:
                raise ValueError("Driver-only mode has no tree parameters")
            settings = {"iterations": 0, "depth": None, "learning_rate": None}
        else:
            ids = lag.ids
            self.driver_codes_ = ids[np.argsort(ids.astype(str), kind="stable")]
            settings = {
                "iterations": self.iterations or 60,
                "depth": self.depth or 4,
                "learning_rate": self.learning_rate or 0.08,
            }
            self.model_ = catboost.CatBoostRegressor(
                **settings,
                cat_features=[0],
                verbose=False,
                allow_writing_files=False,
                thread_count=self.threads,
                random_seed=self.seed,
            )
            self.model_.fit(self._driver_frame(rows), y)
        self.info_ = (
            settings
            | lag.info()
            | {
                "task": "regression",
                "kind": "regression",
                "engine": self.engine,
                "backend": "NumPy" if only else "CatBoost CPU",
                "auxiliary_iterations": 0,
                "rows": len(rows),
                "columns": len(h.features),
                "panel": True,
                "stabilize": self.stabilize,
                "effective_stabilize": self.stabilize,
                "schedule": "pooled driver regression",
                "seed": self.seed,
                "threads": self.threads,
                "driver_pairs": [[str(x), str(z)] for x, z in model.pairs],
                "driver_mean": str(model.mean),
                "driver_shared": model.shared.tolist(),
                "driver_tree_weight": 0.0 if only else 0.45,
                "fitted_cutoff": str(h.as_of),
                "history_reference": None,
                "history_validation_dates": 0,
                "history_change_share": None,
            }
        )

    def _driver_frame(self, rows: Any) -> Any:
        h = self.panel_
        assert h is not None
        x = rows[[h.entity, *h.features]].copy()
        x[h.entity] = self.driver_codes_.get_indexer(rows[h.entity]).astype(str)
        return x

    def _driver_forecast(self, x: Any, *, components: bool = False) -> Any:
        assert self.panel_ is not None and self.drivers_ is not None
        rows = self.panel_.query(x)
        trees = None
        if self.model_ is not None:
            trees = self.model_.predict(
                self._driver_frame(rows), thread_count=self.threads
            )
        return self.drivers_.combine(rows, trees, components=components)

    def _fit_calendar(self, rows: Any, y: np.ndarray) -> None:
        assert self.panel_ is not None and self.calendar_ is not None
        shocks = self.calendar_.bounded
        skip = shocks is not None and shocks.skip
        h = self.panel_
        if self.stabilize == "calendar_only" or skip:
            if shocks is None and not (self.engine == "auto" and self._automatic_trees):
                raise ValueError("Calendar-only mode has no tree parameters")
            info = {
                "task": "regression",
                "kind": "regression",
                "engine": self.engine,
                "backend": "NumPy",
                "iterations": 0,
                "auxiliary_iterations": 0,
                "depth": None,
                "rows": len(y),
                "columns": len(h.features),
                "schedule": "calendar changes without trees",
                "history_reference": None,
                "history_validation_dates": 0,
                "history_change_share": None,
            }
        else:
            # One ordinary fit on exactly the released rows, with the entity as a
            # category. The lag model needs no second ensemble.
            booster = type(self)(
                task="regression",
                engine=self.engine,
                seed=self.seed,
                threads=self.threads,
                depth=self.depth,
                iterations=self.iterations,
                learning_rate=self.learning_rate,
                offset=self.offset,
                smoothing=self.smoothing,
                refinement=self.refinement,
                combination=self.combination,
            )
            self.calendar_table_ = booster.fit(
                rows[[h.entity, *h.features]],
                y,
                categorical=[h.entity, *self.categorical_],
            )
            self.model_ = booster.model_
            info = booster.info_
        if shocks is not None:
            effective = "robust_calendar"
        elif self.calendar_table_ is None:
            effective = "calendar_only"
        else:
            effective = "calendar"
        self.info_ = (
            info
            | self.calendar_.info()
            | {
                "stabilize": self.stabilize,
                "effective_stabilize": effective,
                "panel": True,
                "fitted_cutoff": str(h.as_of),
            }
        )

    def _fit_dynamics(self, rows: Any, x: Any, y: np.ndarray, kind: str) -> bool:
        """Fit the models that replace the trees. True when one of them applies."""
        combined = (
            self.combination in ("auto", "panels", "validated")
            and self.stabilize in ("auto", "none")
            and self.engine == self.smoothing == "auto"
            and self.panel_ is not None
            and kind == "regression"
            and self.anchor_ is None
        )
        if not combined and self.stabilize not in ("adaptive", "trajectory"):
            return False
        hist = self.panel_
        assert hist is not None
        if (
            self.categorical_
            or self.offset != "auto"
            or not self._automatic_trees
            or not all(pd.api.types.is_numeric_dtype(x[k]) for k in hist.features)
        ):
            return False
        effective = "none"
        if combined:
            combine = Validated if self.combination == "validated" else Combined
            self.adaptive_ = combine.learn(hist, rows, x, y, self.seed, self.threads)
            effective = "changes"
        elif self.stabilize == "trajectory":
            shapes = bank(
                hist, rows, x, y, hist.features, partial(Shapes, self.smoothing)
            )
            self.adaptive_ = None if shapes is None else Trajectory(shapes)
        else:
            changes = bank(hist, rows, x, y, hist.features, Dynamics)
            self.adaptive_ = None if changes is None else Adaptive(changes)
        if self.adaptive_ is None:
            return False
        self.model_ = self.adaptive_.model
        self.correction_weight_ = self.adaptive_.weight
        self.calibration_dates_ = self.adaptive_.dates
        self.info_ = {
            "task": self.task_,
            "schedule": "combined panel" if combined else f"{self.stabilize} panel",
            "combination": self.combination,
            "effective_combination": effective,
            "kind": kind,
            "rows": len(rows),
            "columns": len(hist.features),
            "categorical": 0,
            "offset": self.offset,
            "initial_model": "Pooled ridge",
            "relative_to": str(self.model_.level),
            "anchor": None,
            "correction_weight": self.correction_weight_,
            "calibration_dates": self.calibration_dates_,
            "stabilize": self.stabilize,
            "calibrated_entities": len(self.adaptive_.weights),
            "calibration_folds": 0,
            "auxiliary_iterations": 64,
            "depth": 2,
            "learning_rate": 0.18,
            "iterations": 64,
            "backend": "numpy histograms",
            "panel": True,
            "fitted_cutoff": str(hist.as_of),
            "seed": self.seed,
            "threads": self.threads,
        } | self.adaptive_.details()
        return True

    # ----- the starting estimate and the trees ----------------------------------

    def _design(self, x: Any, outcome: np.ndarray, kind: str) -> _Design:
        """Encode the columns, and express the target against a level if it has one."""
        # Keep historical features in the units users observe. Only the model
        # response changes. The anchor must be known at prediction.
        y = outcome
        if self.anchor_ is not None:
            if self.anchor_ not in x or self.anchor_ in self.categorical_:
                raise ValueError("Name a numeric predictor as the anchor")
            y = outcome - self._anchor(x)
        x = encode(x, self.categorical_)
        cats = [i for i, k in enumerate(self.feature_names_) if k in self.categorical_]
        sparse_counts = bool(
            kind == "regression"
            and outcome.min() >= 0
            and np.mean(outcome == 0) > 0.15
            and np.all(outcome == np.floor(outcome))
        )
        numeric = [i for i in x if i not in cats]
        design = _Design(x, y, kind, cats, numeric, sparse_counts)
        if cats:
            design.category_mode = "native"
        if self.panel_ is not None:
            self.panel_.categories = {
                i: x[i].value_counts().head(64).index for i in cats
            }
            self.panel_.pool_rare(x)
            if cats:
                # Label statistics cannot encode the release clock.
                design.options["one_hot_max_size"] = 65
                design.category_mode = "one-hot top 64 + other"
        elif cats and kind == "multiclass":
            # Repeated class-wise target statistics on many small nominal features
            # are expensive. Use equality tests on these instead.
            design.options["one_hot_max_size"] = 16
            design.category_mode = "one-hot up to 16"
        design.smooth = self.offset in ("auto", "stable", "guarded", "range")
        if design.smooth and kind == "regression" and self.anchor_ is None:
            self.relative_ = Relative().fit(x, y, numeric)
            if self.relative_ is not None:
                design.x, level, scale = self.relative_.transform(x)
                design.y = (y - level) / scale
        return design

    def _start(self, design: _Design) -> np.ndarray:
        """Fit the starting estimate and return it for the training rows."""
        x, y, n, d = design.x, design.y, design.n, design.d
        if (
            self.offset == "auto"
            and design.cls
            and 16 <= n <= 1024
            and d * n <= 3_000_000
            and len(self.classes_) <= 32
            and (
                d > n
                or (design.kind == "multiclass" and n < 400)
                or (n < 160 and design.cats)
            )
        ):
            self.offset_ = ClassProjection().fit(x, y, design.numeric, design.cats)
            if self.offset_ is not None:
                base: np.ndarray = self.offset_.predict(x)
                return base
        self.offset_ = Offset(self.offset).fit(x, y, design.kind, design.numeric)
        base = self.offset_.predict(x, training=True)
        return base

    def _schedule(self, design: _Design) -> None:
        """Choose the size of the ensemble from the size and kind of the data.

        The path stays short when a low-signal binary target or intermittent
        counts leave little reliable structure.
        """
        n, d, kind, cls = design.n, design.d, design.kind, design.cls
        defaults: tuple[int, int, float]
        if self.relative_ is not None:
            design.schedule = "changes across related levels"
            defaults = (6, 600, 0.055) if self.offset_.skill > 0.20 else (5, 300, 0.04)
        elif cls and d > 256:
            design.schedule = "wide classification"
            design.options.update(rsm=min(0.5, 160 / d), border_count=64)
            defaults = (5, 400, 0.025 if n < 400 else 0.05)
        elif cls and (n < 160 or (kind == "multiclass" and n < 400)):
            design.schedule = "small classification"
            defaults = (5, 400, 0.016 if kind == "binary" else 0.028)
        elif (kind == "binary" and n >= 1000) or design.sparse_counts:
            design.schedule = "large binary or intermittent counts"
            defaults = (5, 350, 0.04)
        elif kind == "multiclass":
            design.schedule = "multiclass softmax"
            defaults = (6, 500, 0.055)
        else:
            design.schedule = "small sample" if n < 400 else "general"
            rate = (0.038 if cls else 0.055) * (n / 3000) ** 0.25
            defaults = (
                5 if n < 400 else 6,
                500 if n < 1000 else 800,
                float(np.clip(rate, 0.016, 0.10)),
            )
        design.depth = self.depth if self.depth is not None else defaults[0]
        design.trees = self.iterations if self.iterations is not None else defaults[1]
        design.rate = (
            self.learning_rate if self.learning_rate is not None else defaults[2]
        )

    def _fit_trees(self, design: _Design) -> None:
        base = self._start(design)
        x, y, n, kind = design.x, design.y, design.n, design.kind
        # Small binary tables can support splits but very little confidence in those
        # splits. Shrink the combined margin toward the training log odds. This is a
        # heuristic, not a probability guarantee.
        if (
            kind == "binary"
            and self.confidence != "none"
            and self.offset == "auto"
            and n < 256
        ):
            reliability = max(0.0, self.offset_.skill)
            weight = float(
                np.clip(np.sqrt(reliability / (reliability + 0.2)), 0.2, 1.0)
            )
            fade = min(1.0, (256 - n) / 96)
            self.margin_weight_ = 1 - (1 - weight) * fade
            self.log_odds_ = float(np.log((y.sum() + 0.5) / (n - y.sum() + 0.5)))
        self._schedule(design)
        # Subtracting a common level can leave only float64 roundoff. CatBoost
        # stores labels as float32 and rejects a constant target.
        varying = (
            np.ptp(y) > 0 if design.cls else np.float32(y.min()) < np.float32(y.max())
        )
        if not varying or not (x.nunique(dropna=False) > 1).any():
            return
        backend = (
            catboost.CatBoostClassifier if design.cls else catboost.CatBoostRegressor
        )
        self.model_ = backend(
            iterations=design.trees,
            depth=design.depth,
            learning_rate=design.rate,
            thread_count=self.threads,
            random_seed=self.seed,
            allow_writing_files=False,
            verbose=False,
            has_time=self.panel_ is not None,
            **design.options,
        )
        self.model_.fit(
            catboost.Pool(
                x,
                y,
                cat_features=design.cats,
                baseline=base,
                thread_count=self.threads,
            )
        )

    # ----- extra fits beside the trees ------------------------------------------

    def _fit_extras(self, design: _Design) -> None:
        """Add what the training rows support. Every part may be left out."""
        n, d, cls = design.n, design.d, design.cls
        plain = (
            self.panel_ is None
            and self.model_ is not None
            and self._automatic_trees
            and self.confidence == "auto"
            and self.offset == "auto"
        )
        if cls and plain:
            self._fit_confidence(design)
        # A second unconstrained linear fit can rebuild the unstable direction that
        # was just rejected. In that case keep only the trees and the start.
        if self.offset in ("stable", "guarded", "range") and self.offset_.constrained:
            design.smooth = False
        self._skip_large = (
            self.offset == "range"
            and 1024 < n <= 4096
            and d <= 48
            and self.relative_ is None
            and self.engine == self.smoothing == "auto"
            and self.combination == "tables"
            and self.refinement == "analytic"
            and self._automatic_trees
        )
        if self._skip_large:
            design.smooth = False
        ordinary = (
            design.smooth
            and self.panel_ is None
            and self.relative_ is None
            and self.anchor_ is None
            and self.model_ is not None
            and self._automatic_trees
        )
        deleted = None
        if (
            ordinary
            and self.smoothing != "none"
            and not design.cats
            and 48 <= n <= 1024
            and d <= 256
            and not design.sparse_counts
            and (
                not cls
                or (
                    self.locality == "auto"
                    and design.holdout is not None
                    and self.local_ is None
                )
            )
        ):
            deleted = self._fit_surface(design)
        additive = (
            ordinary
            and self.engine == "auto"
            and self.smoothing in ("auto", "uniform", "adaptive")
            and self.combination in ("auto", "tables", "validated", "decay")
            and self.local_ is None
            and 48 <= n <= 4096
        )
        if additive:
            self._fit_additive(design, deleted)
        if self.smoothing == "adaptive":
            self.adjustment_ = Adjustment.fit(
                self, design.x, design.y, design.numeric, design.rate
            )

    def _fit_confidence(self, design: _Design) -> None:
        """Set the scale of the scores, and look at the nearest training rows."""
        x, y, n, d = design.x, design.y, design.n, design.d
        smallest = np.min(np.bincount(y))
        if (
            60 <= n <= 32768
            and d <= 256
            and len(self.classes_) <= 12
            and (design.kind == "binary" or not design.cats)
            and self.offset_.skill < 0.4
            and smallest >= 3
        ):
            # Three more models estimate the scale on rows that each one excluded.
            # Never shuffle a dated panel.
            self.members_, design.holdout = crossfit(
                x, y, design.cats, self.seed, self.threads
            )
            if self.members_ and design.holdout is not None:
                self.inverse_temperature_ = inverse_temperature(
                    design.holdout, y, 0.0, penalty=12.0
                )
        if (
            self.locality == "auto"
            and not design.cats
            and smallest >= 2
            and eligible(n, d, len(self.classes_))
        ):
            self.local_ = LocalEvidence.learn(
                x.to_numpy(float),
                y,
                self.seed,
                design.holdout,
                self.inverse_temperature_,
            )

    def _fit_surface(self, design: _Design) -> np.ndarray | None:
        """Fit the smooth surface. Returns its row-deleted regression estimates."""
        x, y = design.x.to_numpy(float), design.y
        metric = "uniform" if self.smoothing in ("auto", "adaptive") else self.smoothing
        if design.holdout is not None:
            self.surface_ = class_surface(
                x,
                y,
                self.seed,
                design.holdout,
                self.inverse_temperature_,
                members=self.members_,
                primary=self.model_,
                mode=metric,
            )
            return None
        found: dict[str, Any] = {}
        weights = tree_scales(self.model_, design.n, design.d, metric)
        self.surface_ = Surface.learn(x, y, False, axes=weights, diagnostics=found)
        return found.get("deleted")

    def _fit_additive(self, design: _Design, deleted: np.ndarray | None) -> None:
        """Fit slopes, bends and products of columns, each with a bounded weight."""
        x, y, n, d, cls = design.x, design.y, design.n, design.d, design.cls
        assert self.offset_ is not None
        products = not cls and 2 <= d <= 24 and self.refinement != "none"
        work: dict[str, Any] | None = {} if products else None
        if d <= 48 and (
            not cls or (self.confidence == "auto" and len(self.classes_) <= 12)
        ):
            holdout = design.holdout
            self.effects_ = Effects.learn(
                x,
                y,
                design.cats,
                cls,
                None if holdout is None else holdout * self.inverse_temperature_,
                deleted,
                work=work,
            )
        if products:
            smooth = self.surface_.skill if self.surface_ is not None else 0.0
            effect = self.effects_.skill if self.effects_ is not None else 0.0
            if max(0.0, smooth, effect, self.offset_.skill) < 0.96:
                pair = Interactions.learn(x, y, design.cats, work=work)
                if (
                    pair is not None
                    and pair.skill > 0.05
                    and pair.gain > 0
                    and pair.skill >= smooth
                ):
                    pair.weight = 0.10
                    self.interactions_ = pair
        if self.effects_ is None:
            return
        if self.interactions_ is not None:
            self.effects_ = RefinedCurve(self.effects_, self.interactions_)
        if self.refinement != "analytic":
            return
        if self.combination == "decay":
            # The fixed-size additive basis can underfit interactions that well
            # supported trees can represent. Dampen it as rows increase.
            self.effects_share_ = 1 / (1 + (n / 500) ** 2)
            self.effects_.weight *= self.effects_share_
        elif self.offset == "guarded" and self.combination == "tables":
            # Read the last reported fit metric. Do not rescore the training set.
            # Ordered categorical statistics can change on a new call.
            logged = self.model_.get_evals_result()["learn"]["RMSE"][-1]
            self.effects_limit_ = float(logged)
            self.effects_share_ = residual_weight(
                self.effects_limit_, float(np.std(y)), self.effects_.skill
            )

    # ----- the record of a fit --------------------------------------------------

    def _effective_stabilize(self) -> str:
        if self.panel_ is None:
            return "none"
        if self.lag_forecast_ is not None:
            return "recent" if self._automatic_history else self.stabilize
        if self.autoregression_ is not None:
            return "paired" if self._automatic_history else self.stabilize
        # Only "discount" and "pooled" replay later dates before the trees.
        return self.stabilize if self.calibration_dates_ else "none"

    def _describe(self, design: _Design) -> dict[str, Any]:
        past = self.autoregression_
        offset, relative, surface = self.offset_, self.relative_, self.surface_
        effects, pair, local = self.effects_, self.interactions_, self.local_
        curve = isinstance(effects, RefinedCurve)
        fitted = self.model_ is not None
        info: dict[str, Any] = {
            "task": self.task_,
            "kind": design.kind,
            "rows": design.n,
            "columns": design.d,
            "categorical": len(design.cats),
            "categorical_mode": design.category_mode,
            "seed": self.seed,
            "threads": self.threads,
            # The trees.
            "engine": self.engine,
            "backend": "CatBoost CPU" if fitted else "constant",
            "schedule": design.schedule,
            "iterations": design.trees if fitted else 0,
            "depth": design.depth,
            "learning_rate": design.rate,
            "feature_fraction": design.options.get("rsm", 1.0),
            # The starting estimate.
            "offset": self.offset,
            "initial_model": type(offset).__name__,
            "anchor": None if self.anchor_ is None else str(self.anchor_),
            "relative_to": (
                str(self.feature_names_[relative.reference]) if relative else None
            ),
            "scale_exponent": relative.exponent if relative else None,
            "linear_skill": offset.skill,
            "linear_scale": offset.factor,
            "linear_constrained": getattr(offset, "constrained", False),
            "linear_exposure": getattr(offset, "exposure", None),
            "penalty": offset.penalty,
            "initial_sensitivity": getattr(offset, "sensitivity", None),
            "range_change": getattr(offset, "range_change", None),
            "range_drift": getattr(offset, "range_drift", None),
            "range_folds": getattr(offset, "range_folds", 0),
            "range_skip_large": self._skip_large,
            # Class confidence.
            "confidence": self.confidence,
            "margin_weight": self.margin_weight_,
            "inverse_temperature": self.inverse_temperature_,
            "calibration_folds": len(self.members_),
            "auxiliary_iterations": sum(m.tree_count_ for m in self.members_),
            "locality": self.locality,
            "local_weights": local.weights.tolist() if local else [],
            "local_gain": local.gain if local else None,
            "tree_scale": local.tree if local else 1.0,
            # The smooth surface.
            "smoothing": self.smoothing,
            "smooth_weight": surface.weight if surface else 0.0,
            "smooth_skill": surface.skill if surface else None,
            "smooth_kernels": (
                {key: list(item[:2]) for key, item in surface.terms.items()}
                if surface
                else {}
            ),
            "smooth_axes": (
                surface.axes.tolist() if surface and surface.axes is not None else []
            ),
            "linear_basis": (
                None if not surface else "features" if surface.primal else "rows"
            ),
            # The additive terms.
            "combination": self.combination,
            "effective_combination": "effects" if effects else "none",
            "effects_weight": effects.weight if effects else 0.0,
            "effects_skill": effects.skill if effects else None,
            "effects_reference": effects.reference if effects else None,
            "effects_curves": effects.curve_share if effects else None,
            "effects_retention": self.effects_share_,
            "effects_limit": self.effects_limit_,
            "refinement": self.refinement,
            "refinement_target": (
                "curve" if curve else "prediction" if pair is not None else None
            ),
            "interaction_weight": pair.weight if pair else 0.0,
            "interaction_gain": pair.gain if pair else None,
            # The panel.
            "panel": self.panel_ is not None,
            "fitted_cutoff": None if self.panel_ is None else str(self.panel_.as_of),
            "stabilize": self.stabilize,
            "effective_stabilize": self._effective_stabilize(),
            "correction_weight": self.correction_weight_,
            "calibration_dates": self.calibration_dates_,
            "calibrated_entities": (
                0 if self.panel_ is None else len(self.panel_.local_weights)
            ),
            "history_weight": past.weight if past else 0.0,
            "history_median_weight": (
                past.weight * past.median_fraction if past else 0.0
            ),
            "history_validation_dates": past.validation_dates if past else 0,
            "history_change_share": past.change_share if past else None,
            "history_lags": past.lags if past else 0,
            "history_reference": str(past.column) if past else None,
        }
        if self.lag_forecast_ is not None:
            info.update(self.lag_forecast_.info())
        if self.adjustment_ is not None:
            info.update(self.adjustment_.info())
        return info

    # ----- prediction -----------------------------------------------------------

    @billed("PyraBoost.predict")
    def predict(self, X: Any) -> np.ndarray:
        """Predict one value, or one class, for each row of ``X``.

        Parameters
        ----------
        X : array, pandas or polars frame, or PanelFrame
            The features under their training names. On a panel, also the entity,
            the time and the ``available_at`` column, for decisions at or after
            the cutoff.

        Returns
        -------
        numpy.ndarray
            One prediction per row, in the order of ``X``.
        """
        if hasattr(self, "classes_"):
            out: np.ndarray = self.classes_[self.predict_proba(X).argmax(1)]
            return out
        return self.decision_function(X)

    @billed("PyraBoost.predict")
    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities, one column per entry of ``classes_``."""
        raw = self.decision_function(X)
        if self.task_ != "classification":
            raise ValueError("Probabilities require a classifier")
        if raw.ndim == 1:
            p = special.expit(raw)
            return np.column_stack([1 - p, p])
        out: np.ndarray = special.softmax(raw, axis=1)
        return out

    @billed("PyraBoost.predict")
    def decision_function(self, X: Any) -> np.ndarray:
        """The prediction of a regression, or the log-odds scores of a classifier."""
        x = self._read(X)
        raw = self._forecast(x)
        scale = self.change_calibration_
        return raw if scale is None else scale.apply(x, raw)

    def predict_components(self, X: Any) -> dict[str, np.ndarray]:
        """The parts of a prediction, one array per part.

        Available after ``smoothing="adaptive"``, and on a panel whose fit uses a
        lag, calendar or driver model. Driver models expose ``driver_forecast``,
        its contributions before clipping and the tree weight. ``trees`` and ``lag_forecast`` are the two
        estimates, ``tree_weight`` the share of the first, and ``prediction`` the
        result. A part that does not apply to a row is NaN.
        """
        x = self._read(X)
        if getattr(self, "drivers_", None) is not None:
            result = self._driver_forecast(x, components=True)
        elif self.calendar_ is not None:
            result = self._calendar_forecast(x, components=True)
        elif self.lag_forecast_ is not None:
            assert self.panel_ is not None
            tree = self._score(self.panel_.transform(x))
            result = self.lag_forecast_.combine(x, tree, components=True)
        elif self.adjustment_ is not None:
            result = self._score(x, components=True)
        else:
            raise ValueError(
                "This fit has no parts to show. They need an active lag or calendar "
                'model, or smoothing="adaptive"'
            )
        scale = self.change_calibration_
        if scale is not None:
            result["uncalibrated"] = result["prediction"]
            result["prediction"] = scale.apply(x, result["uncalibrated"])
        parts: dict[str, np.ndarray] = result
        return parts

    def with_change_calibration(
        self,
        history: Any,
        *,
        reference: Any,
        as_of: Any = None,
        forecast: Any = "forecast",
        target: Any = None,
        known_at: Any = None,
        time: Any = None,
        entity: Any = None,
    ) -> PyraBoost:
        """A copy that keeps only the useful share of each forecast change.

        The share is one number in [0, 1], fitted by least squares on earlier
        forecasts whose outcome is known. No trees are trained. Calling this again
        replaces the share.

        Parameters
        ----------
        history : pandas or polars frame, or PanelFrame
            A log of forecasts as they were made, before any such calibration, by
            a model that had not seen the outcome. It needs a decision time, a
            release time, the reference at that time, the forecast and the
            outcome. Rows without a released outcome are ignored.
        reference : str or int
            A numeric feature: the level that a forecast moves away from.
        as_of : date or number
            The cutoff for released outcomes. A panel fit supplies its own.
        forecast, target, known_at, time, entity : str, optional
            Column names in the log. They default to the names of a panel fit, or
            to ``forecast``, ``target``, ``known_at``, ``time`` and ``entity``.

        Returns
        -------
        PyraBoost
            The copy. ``info_["change_weight"]`` is the share it keeps.
        """
        if not hasattr(self, "info_") or self.task_ != "regression":
            raise ValueError("Fit a regression before calibrating changes")
        scale = ChangeCalibration.fit(
            self, history, reference, as_of, forecast, target, known_at, time, entity
        )
        calibrated = copy(self)
        calibrated.change_calibration_ = scale
        calibrated.info_ = self.info_ | scale.info()
        return calibrated

    def _read(self, X: Any) -> Any:
        if not hasattr(self, "info_"):
            raise ValueError("Fit PyraBoost before prediction")
        if self.panel_ is None:
            x = table(X)
        else:
            axes(X, self.panel_.entity, self.panel_.time)
            x = table(X, self.panel_.columns(training=False))
        note_size(*x.shape)
        return x

    def _anchor(self, x: Any) -> np.ndarray:
        a = numbers(x[self.anchor_])
        if not np.isfinite(a).all():
            raise ValueError("An anchor must be finite on every eligible row")
        return a

    def _calendar_forecast(self, x: Any, *, components: bool = False) -> Any:
        assert self.panel_ is not None and self.calendar_ is not None
        h = self.panel_
        rows = h.query(x)
        tree = None
        if self.calendar_table_ is not None:
            tree = self.calendar_table_.predict(rows[[h.entity, *h.features]])
        return self.calendar_.combine(rows, tree, components=components)

    def _forecast(self, x: Any) -> np.ndarray:
        """Everything but the change calibration."""
        out: np.ndarray
        if getattr(self, "drivers_", None) is not None:
            out = self._driver_forecast(x)
            return out
        if self.calendar_ is not None:
            out = self._calendar_forecast(x)
            return out
        panel = self.panel_
        if panel is None:
            out = self._score(x)
            return out if self.anchor_ is None else out + self._anchor(x)
        rows = x
        x = panel.transform(rows)
        if self.adaptive_ is not None:
            out = self.adaptive_.predict(panel, rows, x)
            return out
        out = self._score(x)
        if self.anchor_ is not None:
            out += self._anchor(x)
        if self.correction_weight_ < 1 or panel.local_weights:
            last = x["__pyra_last"].to_numpy()
            # An unseen entity has no last value to return to.
            use = x["__pyra_support"].to_numpy() > 0
            weight: Any = self.correction_weight_
            if panel.local_weights:
                known = (panel.local_weights.get(k, weight) for k in rows[panel.entity])
                weight = np.fromiter(known, dtype=float)[use]
            out[use] = last[use] + weight * (out[use] - last[use])
        if self.autoregression_ is not None:
            out = self.autoregression_.combine(panel, rows, out)
        if self.lag_forecast_ is not None:
            out = self.lag_forecast_.combine(rows, out)
        return out

    def _score(self, x: Any, *, components: bool = False) -> Any:
        """The start, the trees and the extra fits, without panel history."""
        missing = [k for k in self.feature_names_ if k not in x]
        extra = [k for k in x if k not in self.feature_names_]
        if missing or extra:
            raise ValueError(
                "Features differ from the training schema. "
                f"Missing: {missing}. Not seen in training: {extra}"
            )
        x = encode(x.loc[:, list(self.feature_names_)], self.categorical_)
        if self.panel_ is not None:
            self.panel_.pool_rare(x)
        if self.relative_ is not None:
            x, level, scale = self.relative_.transform(x)
        raw = self.offset_.predict(x)
        if self.model_ is not None:
            raw += self._raw_scores(self.model_, x)
        if self.margin_weight_ < 1:
            raw = self.log_odds_ + self.margin_weight_ * (raw - self.log_odds_)
        if self.members_:
            # Average the three extra models in log odds. The model fitted on all
            # rows keeps one third of the combined weight.
            scores: Any = sum(self._raw_scores(m, x) for m in self.members_)
            other = scores / len(self.members_)
            raw = self.inverse_temperature_ * (raw + 2.0 * other) / 3.0
        if self.local_ is not None:
            raw = self.local_.combine(x.to_numpy(float), raw)
        kept = self.adjustment_
        tree = raw
        idle = kept is not None and kept.weight == 0.0 and not kept.columns
        if idle and not components:
            # No share and no range check: the smooth parts are not needed.
            return raw
        if self.surface_ is not None:
            w = self.surface_.weight
            raw = (1 - w) * raw + w * self.surface_.predict(x.to_numpy(float))
        if self.effects_ is not None:
            corrected = self.effects_.combine(x, raw)
            if self.effects_limit_ is None:
                raw = corrected
            else:
                raw = bounded(raw, corrected, self.effects_limit_, self.effects_share_)
        elif self.interactions_ is not None:
            raw = self.interactions_.combine(x, raw)
        if self.relative_ is not None:
            raw, tree = level + scale * raw, level + scale * tree
        if kept is None:
            return raw
        final = kept.combine(x, tree, raw)
        if components:
            return {"trees": tree, "smoothed": raw, "prediction": final}
        return final

    def _raw_scores(self, model: Any, x: Any) -> np.ndarray:
        scores: np.ndarray = model.predict(
            x, prediction_type="RawFormulaVal", thread_count=self.threads
        )
        return scores
