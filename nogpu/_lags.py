"""Explicit frozen one-step models with a constant observation delay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._internal._deps import require

# (difference lags, seasonal pair, ridge penalty). Three settings per cycle
# selected on simulated autoregressions, seasonal waves and random walks.
_Setting = tuple[int, bool, float]
_SETTINGS: dict[int, tuple[_Setting, ...]] = {
    7: ((3, True, 1.0), (16, True, 10.0), (8, True, 100.0)),
    24: ((3, True, 10.0), (16, False, 1.0), (3, True, 100.0)),
    52: ((3, True, 10.0), (3, False, 100.0), (8, True, 0.1)),
}


def _prefix(data: Any, origin: int, delay: int) -> np.ndarray:
    # Slicing before conversion keeps a future string or sentinel out of
    # dtype inference. No target at or after origin-delay is readable.
    if not isinstance(data, (list, tuple, np.ndarray, range)):
        raise TypeError("Pass a regular numeric sequence or 1D array")
    raw = np.asarray(data[: origin - delay])
    if raw.ndim != 1 or len(raw) != origin - delay or raw.dtype.kind not in "iuf":
        raise ValueError(
            "A complete numeric history is required up to the release cutoff"
        )
    y = raw.astype(np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Non-finite value in released history")
    return y


def _design(
    y: np.ndarray, t: np.ndarray, season: int, delay: int
) -> tuple[np.ndarray, np.ndarray]:
    lag = y[t[:, None] - delay - 1 - np.arange(17)]
    anchor = lag[:, 0]
    seasonal = t - season
    return np.column_stack(
        (lag[:, :-1] - lag[:, 1:], y[seasonal] - anchor, y[seasonal] - y[seasonal - 1])
    ), anchor


def _coefficients(
    x: np.ndarray, y: np.ndarray, config: _Setting
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n, seasonal, alpha = config
    cols = list(range(n)) + ([16, 17] if seasonal else [])
    X = x[:, cols]
    center = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1
    z = (X - center) / scale
    offset = float(y.mean())
    beta = np.linalg.solve(
        z.T @ z + alpha * np.eye(len(cols)), (z.T @ (y - offset))[:, None]
    )[:, 0]
    return center, scale, beta, offset


def _ridge(
    x: np.ndarray,
    config: _Setting,
    params: tuple[np.ndarray, np.ndarray, np.ndarray, float],
) -> np.ndarray:
    n, seasonal, _ = config
    center, scale, beta, offset = params
    cols = list(range(n)) + ([16, 17] if seasonal else [])
    return offset + ((x[:, cols] - center) / scale) @ beta


@dataclass(frozen=True, eq=False)
class LagPredictor:
    """Frozen per-series model. Only newly released lag inputs advance."""

    origin: int
    delay: int
    season: int
    model: str
    setting: _Setting | None
    _params: Any

    def predict(self, data: Any, *, origin: int) -> float:
        """Predict the observation at a zero-based decision index.

        Parameters
        ----------
        data
            The same regular sequence, including any newly released history.
        origin
            Index to predict. Must be at least the original fit origin.

        Returns
        -------
        float
            One prediction using only data before origin minus delay.

        Raises
        ------
        ValueError
            For an earlier decision or an incomplete released history.
        """
        if (
            isinstance(origin, bool)
            or not isinstance(origin, int)
            or origin < self.origin
        ):
            raise ValueError("Cannot predict before the fit origin")
        y = _prefix(data, origin, self.delay)
        x, anchor = _design(y, np.array([origin]), self.season, self.delay)
        if self.setting is not None:
            residual = _ridge(x, self.setting, self._params)[0]
        else:
            residual = self._params.predict(x)[0]
        answer = float(anchor[0] + residual)
        if not np.isfinite(answer):
            raise ValueError("Non-finite prediction. Rescale the input")
        return answer


def fit_lags(
    data: Any, *, origin: int, season: int, delay: int = 0, model: str = "ridge"
) -> LagPredictor:
    """Fit a frozen lag regressor on one regularly sampled series.

    Parameters
    ----------
    data
        One list or one-dimensional array. No revisions or irregular release
        clocks. Supply only the history of one entity.
    origin
        Zero-based index of the first forecast. Observations and labels from
        index origin minus delay onwards are withheld.
    season
        Known cycle length, strictly greater than delay. The synthetic
        portfolio supports 7, 24 or 52 steps.
    delay
        Number of extra unobserved steps, from zero through sixteen.
    model
        "ridge" uses eight differences. "prior" chooses one of three ridge
        settings by three forward validation blocks. "tree" fits a small
        direct tree. "distilled" fits the same tree with targets blended
        with earlier-only forest forecasts. Both tree options require the
        ml extra. No option changes the automatic forecast model.

    Returns
    -------
    LagPredictor
        Frozen predictor with the requested clock and chosen setting.

    Raises
    ------
    ValueError
        For unsupported settings or insufficient visible data.

    Leak-safety
    -----------
    Each fit slices the labels at its own release boundary. The teacher
    fits three times, once before each held block. Each teacher prediction
    uses the lags then available. Scaling is refit only on training rows.
    Never use this fixed-delay shortcut for a series with irregular releases.

    Examples
    --------
    >>> from nogpu import ng
    >>> model = ng.fit_lags([5.0] * 160, origin=160, season=7)
    >>> model.predict([5.0] * 160, origin=160)
    5.0
    """
    if any(
        not isinstance(i, int) or isinstance(i, bool) for i in (origin, season, delay)
    ):
        raise ValueError("Use integer origin, season and delay")
    if delay < 0 or delay > 16 or season <= delay:
        raise ValueError("Use 0 <= delay <= 16 and season > delay")
    if model not in ("ridge", "prior", "tree", "distilled"):
        raise ValueError("model must be ridge, prior, tree or distilled")
    first = max(56, season + 1)
    minimum = first + 12 + delay
    if model in ("prior", "distilled"):
        minimum += 72 + (delay if model == "distilled" else 0)
    if origin < minimum:
        raise ValueError(f"Use an origin of at least {minimum} steps")
    y = _prefix(data, origin, delay)
    rows = np.arange(first, len(y))
    x, anchor = _design(y, rows, season, delay)
    target = y[rows] - anchor
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite lag differences. Rescale the input")
    config: _Setting = (8, False, 1.0)
    if model == "prior":
        if season not in _SETTINGS:
            raise ValueError("Use season=7, 24 or 52 with the synthetic portfolio")
        portfolio = _SETTINGS[season]
        losses = []
        for at in range(origin - 72, origin, 24):
            # Training excludes unreleased labels. By the outer decision,
            # all eight outcomes in each inner validation fold are known.
            stop = at - delay - first
            val = slice(at - first, at - first + 8)
            losses.append(
                [
                    np.abs(
                        _ridge(
                            x[val],
                            option,
                            _coefficients(x[:stop], target[:stop], option),
                        )
                        - target[val]
                    ).mean()
                    for option in portfolio
                ]
            )
        config = portfolio[int(np.mean(losses, axis=0).argmin())]
    if model in ("prior", "ridge"):
        return LagPredictor(
            origin, delay, season, model, config, _coefficients(x, target, config)
        )
    tree = require("sklearn.tree", feature="lag tree")
    labels = target.copy()
    if model == "distilled":
        ensemble = require("sklearn.ensemble", feature="lag distillation")
        for at in range(len(y) - 72, len(y), 24):
            stop = at - delay - first
            held = slice(at - first, at - first + 24)
            teacher = ensemble.ExtraTreesRegressor(
                n_estimators=12,
                max_depth=6,
                min_samples_leaf=2,
                random_state=791,
                n_jobs=1,
            )
            teacher.fit(x[:stop], target[:stop])
            labels[held] = 0.5 * (target[held] + teacher.predict(x[held]))
    student = tree.DecisionTreeRegressor(
        max_depth=4, min_samples_leaf=4, random_state=993
    )
    student.fit(x, labels)
    return LagPredictor(origin, delay, season, model, None, student)
