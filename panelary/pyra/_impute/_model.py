"""The estimator: fit on the first rows, then fill the rows that follow."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from panelary.pyra._array import matrix
from panelary.pyra._impute import _blend, _gaussian
from panelary.pyra._impute._gaussian import Gaussian
from panelary.pyra._impute._season import Season
from panelary.pyra._impute._temporal import Carry, Joint

#: Warm-up rows used when none are asked for, and the fewest that are accepted.
WARMUP = {"fast": 200, "balanced": 500}
FEWEST = {"fast": 30, "balanced": 300}
#: Readings a column needs in the warm-up to be modelled at all.
READINGS = 20

#: Rows the joint filter runs through before the first row it has to fill.
_LEAD_IN = 1000
#: Share and largest number of warm-up rows on which the mix is learned.
_TRIAL, _TRIAL_MAX = 0.3, 3000
#: Seeds of the gaps the balanced preset hides in the warm-up.
_SEED_CORRECTION, _SEED_MIX = 1001, 4040


@dataclass
class _Guesses:
    """Every gap of a stretch of rows, and what each part of the model says."""

    t: np.ndarray
    j: np.ndarray
    season: np.ndarray
    main: np.ndarray
    others: np.ndarray | None = None  # one column each: joint filter, last reading
    age: np.ndarray | None = None


class _Parts:
    """Everything that is learned from the first rows, and the state they leave."""

    def __init__(
        self,
        x: np.ndarray,
        menu: tuple[int, ...],
        balanced: bool,
        beta: np.ndarray | None = None,
    ) -> None:
        self.start, d = x.shape
        self.menu, self.balanced = menu, balanced
        self.season = Season.fit(x, menu)
        level = x - self.season.warmup
        mean, cov, self.rows = _gaussian.fit(level)
        self.normal = Gaussian.of(mean, cov)
        _, resid = _gaussian.read(level, self.normal)
        seen = np.isfinite(x)
        self.carry = Carry.fit(resid, seen)
        _, self.carried = self.carry.run(resid, seen, self.carry.start())
        if not balanced:
            return
        self.beta = self._learn_correction(x) if beta is None else beta
        empty = _blend.Memory.empty(d, menu)
        _, self.memory = _blend.Recent.track(x, level - mean, resid, 0, empty)
        self.joint = Joint.fit(level, self.normal)
        _, self.filtered = self.joint.run(level[-_LEAD_IN:])

    def _learn_correction(self, x: np.ndarray) -> np.ndarray:
        """Hide readings, fill them like real gaps, and learn from the errors."""
        d = x.shape[1]
        mean = self.normal.mean
        hidden = _blend.make_gaps(np.isfinite(x), _SEED_CORRECTION)
        level = np.where(hidden, np.nan, x - self.season.warmup)
        across, resid = _gaussian.stream(level, 0, self.normal, self.rows)
        ahead, _ = self.carry.run(resid, np.isfinite(level), self.carry.start())
        empty = _blend.Memory.empty(d, self.menu)
        recent, _ = _blend.Recent.track(level, level - mean, resid, 0, empty)
        t, j = np.nonzero(hidden)
        plain = across[t, j] + ahead[t, j] - mean[j]
        given = _blend.clues((t, j), recent, across[t, j] - mean[j], plain, self.menu)
        truth = x[t, j] - self.season.warmup[t, j] - mean[j]
        return _blend.fit_correction(given, truth - plain, j, d)

    def guess(self, x: np.ndarray) -> _Guesses:
        """Every part's fill for the gaps of ``x``, the rows after the first."""
        seen = np.isfinite(x)
        season = self.season.rows(x)
        level = x - season
        across, resid = _gaussian.stream(level, self.start, self.normal, self.rows)
        ahead, _ = self.carry.run(resid, seen, self.carried)
        t, j = np.nonzero(~seen)
        main = across[t, j] + ahead[t, j]
        if not self.balanced:
            return _Guesses(t, j, season[t, j], main)
        mean = self.normal.mean
        recent, _ = _blend.Recent.track(x, level - mean, resid, self.start, self.memory)
        plain = main - mean[j]
        given = _blend.clues((t, j), recent, across[t, j] - mean[j], plain, self.menu)
        main = main + np.einsum("np,np->n", given, self.beta[j])
        joint, _ = self.joint.run(level, self.filtered)
        others = np.column_stack([joint[t, j], recent.value[t, j] - season[t, j]])
        return _Guesses(t, j, season[t, j], main, others, recent.age[t, j])


class _Fitted:
    """The model for one matrix whose columns all have something to learn from."""

    def __init__(self, x: np.ndarray, menu: tuple[int, ...], balanced: bool) -> None:
        self.parts = _Parts(x, menu, balanced)
        self.mix = self._learn_mix(x, menu) if balanced else None

    def _learn_mix(self, x: np.ndarray, menu: tuple[int, ...]) -> np.ndarray:
        """Weigh the guesses by how they do on hidden readings of the last rows.

        For this the parts are fitted again, on the rows before those, so that
        they are judged on rows they have not seen. Only the correction is shared.
        """
        n, d = x.shape
        cut = n - int(min(_TRIAL * n, _TRIAL_MAX))
        hidden = np.zeros(x.shape, dtype=bool)
        hidden[cut:] = _blend.make_gaps(np.isfinite(x[cut:]), _SEED_MIX)
        masked = np.where(hidden, np.nan, x)
        g = _Parts(masked[:cut], menu, True, self.parts.beta).guess(masked[cut:])
        assert g.others is not None and g.age is not None
        ours = hidden[cut:][g.t, g.j]
        main, col = g.main[ours], g.j[ours]
        offers = _blend.shares(g.others[ours] - main[:, None], g.age[ours])
        truth = x[cut:][g.t[ours], col] - g.season[ours]
        return _blend.fit_mix(offers, truth - main, col, d)

    def fill(self, x: np.ndarray) -> np.ndarray:
        g = self.parts.guess(x)
        value = g.season + g.main
        if self.mix is not None:
            assert g.others is not None and g.age is not None
            offers = _blend.shares(g.others - g.main[:, None], g.age)
            value = value + np.einsum("np,np->n", offers, self.mix[g.j])
        out = x.copy()
        out[g.t, g.j] = value
        return out


def _checked(x: Any) -> np.ndarray:
    x = matrix(x, finite=False)
    if np.isinf(x).any():
        raise ValueError("Infinite values found. Mark missing readings with NaN.")
    return x


class PyraImpute:
    """Fill gaps in several related time series, from the past only.

    The model learns from the first rows (the warm-up) and then reads the rows
    that follow in order. A gap is filled from what the other columns say in the
    same row, from how the column has recently differed from them, and from its
    daily and weekly pattern. It keeps learning as rows arrive.

    Parameters
    ----------
    preset : {"fast", "balanced"}, default "fast"
        Both were measured at `nogpu.ai <https://nogpu.ai/d/imp>`_ and scored
        about the same there, ``"fast"`` slightly ahead. It is the default
        because it also does less work and gets by with a shorter warm-up.
        ``"balanced"`` adds a second filter, the last reading and a learned
        correction, and mixes them by the age of the gap. Try it when whole rows
        go missing at once, or when columns wander without returning to a mean.
    season : sequence of int or None, default (24, 168)
        Cycle lengths to look for, in rows. The default suits hourly data: a day
        and a week. A cycle is only used if it predicts the end of the warm-up
        better, and if the warm-up holds about four of them. ``None`` looks for
        no cycle.

    Attributes
    ----------
    n_rows_ : int
        Rows of the warm-up.
    modelled_ : numpy.ndarray of bool
        Which columns are filled. A column with fewer than 20 readings in the
        warm-up, or with only one value there, gives nothing to learn from. Its
        gaps stay NaN and it is not used for the others.

    Leak-safety
    -----------
    Point in time. A fill uses the warm-up and the rows up to its own, never a
    later one, and it is final: adding, removing or changing later rows leaves
    it the same to the last bit. Gaps inside the warm-up are not filled, because
    the model was fitted on all of those rows.

    Notes
    -----
    Rows are taken to be evenly spaced in time. Each column is scaled by its mean
    and standard deviation in the warm-up, so units do not matter. The online
    update follows Cappé and Moulines (2009), "On-line expectation-maximization
    algorithm for latent data models"; the mix of ``"balanced"`` is a stacked
    regression in the sense of Breiman (1996).

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraImpute
    >>> rng = np.random.default_rng(0)
    >>> common = rng.normal(size=(300, 1))
    >>> x = 20 + common * [1.0, 2.0, 3.0] + 0.01 * rng.normal(size=(300, 3))
    >>> truth = x[250, 0]
    >>> x[250, 0] = np.nan

    Fit on the first 200 rows and fill the rest:

    >>> model = PyraImpute().fit(x[:200])
    >>> filled = model.readout(x[200:])
    >>> bool(abs(filled[50, 0] - truth) < 0.05)
    True

    The same in one call, for the whole matrix:

    >>> bool(PyraImpute().impute(x, warmup=200)[250, 0] == filled[50, 0])
    True
    """

    def __init__(
        self, preset: str = "fast", *, season: Sequence[int] | None = (24, 168)
    ) -> None:
        if preset not in WARMUP:
            raise ValueError(f"preset must be one of {sorted(WARMUP)}, got {preset!r}")
        menu = () if season is None else tuple(season)
        if any(int(p) != p or p < 2 for p in menu) or len(set(menu)) < len(menu):
            raise ValueError(
                f"season must hold different whole numbers of rows from 2, got {season}"
            )
        self.preset = preset
        self.season = season
        self._menu = tuple(int(p) for p in menu)

    def __repr__(self) -> str:
        return f"PyraImpute(preset={self.preset!r}, season={self.season!r})"

    def fit(self, X: Any) -> PyraImpute:
        """Learn from the warm-up.

        Parameters
        ----------
        X : array-like of shape (rows, columns)
            The first rows of the series, oldest first, NaN where missing.

        Returns
        -------
        PyraImpute
            The fitted model.
        """
        return self._fit_or_warn(_checked(X))

    def _fit_or_warn(self, x: np.ndarray) -> PyraImpute:
        self._fit(x)
        if not self.modelled_.any():
            raise ValueError(
                f"No column has {READINGS} readings and more than one value in the "
                f"{self.n_rows_} warm-up rows, so there is nothing to learn from"
            )
        if not self.modelled_.all():
            warnings.warn(
                f"Columns {np.flatnonzero(~self.modelled_).tolist()} have fewer than "
                f"{READINGS} readings, or only one value, in the warm-up. Their gaps "
                "stay empty. A longer warm-up may help.",
                UserWarning,
                stacklevel=3,
            )
        return self

    def _fit(self, x: np.ndarray) -> None:
        if len(x) < FEWEST[self.preset]:
            raise ValueError(
                f"preset={self.preset!r} needs a warm-up of at least "
                f"{FEWEST[self.preset]} rows, got {len(x)}"
            )
        self.n_rows_ = len(x)
        seen = np.isfinite(x)
        low = np.where(seen, x, np.inf).min(axis=0)
        high = np.where(seen, x, -np.inf).max(axis=0)
        # "One value" allows for rounding in the last digits.
        varies = high - low > 1e-13 * np.maximum(np.abs(high), np.abs(low))
        self.modelled_ = (seen.sum(axis=0) >= READINGS) & varies
        if self.modelled_.any():
            use = x[:, self.modelled_]
            self._mean, self._sd = np.nanmean(use, axis=0), np.nanstd(use, axis=0)
            self._model = _Fitted(
                (use - self._mean) / self._sd, self._menu, self.preset == "balanced"
            )

    def readout(self, X: Any) -> np.ndarray:
        """Fill the rows that follow the warm-up.

        The model does not change, so this can be called again. To add rows
        later, pass all rows since the warm-up once more: the earlier fills come
        back the same.

        Parameters
        ----------
        X : array-like of shape (rows, columns)
            The rows right after the ones passed to :meth:`fit`, oldest first,
            NaN where missing.

        Returns
        -------
        numpy.ndarray of shape (rows, columns)
            ``X`` with its gaps filled. Readings are returned as they are.
        """
        if not hasattr(self, "modelled_"):
            raise RuntimeError("Call fit with the warm-up rows before readout")
        x = _checked(X)
        if x.shape[1] != len(self.modelled_):
            raise ValueError(
                f"Expected {len(self.modelled_)} columns as in fit, got {x.shape[1]}"
            )
        out = x.copy()
        if self.modelled_.any():
            use = x[:, self.modelled_]
            level = self._model.fill((use - self._mean) / self._sd)
            out[:, self.modelled_] = np.where(
                np.isfinite(use), use, self._mean + self._sd * level
            )
        return out

    def impute(self, X: Any, warmup: int | None = None) -> np.ndarray:
        """Fit on the first ``warmup`` rows and fill the ones after them.

        Parameters
        ----------
        X : array-like of shape (rows, columns)
            The whole series, oldest first, NaN where missing.
        warmup : int, optional
            Rows to learn from. Default 200 for ``"fast"``, 500 for ``"balanced"``.

        Returns
        -------
        numpy.ndarray of shape (rows, columns)
            ``X`` with the gaps after the warm-up filled. The warm-up rows are
            returned as they are, gaps included.
        """
        x = _checked(X)
        n = check_warmup(warmup, self.preset)
        if len(x) <= n:
            raise ValueError(
                f"The series has {len(x)} rows and the first {n} are the warm-up, "
                "so there is nothing to fill. Pass a smaller warmup or more rows."
            )
        self._fit_or_warn(x[:n])
        return np.vstack([x[:n], self.readout(x[n:])])


def check_warmup(warmup: int | None, preset: str) -> int:
    """``warmup`` as a number of rows, checked."""
    if warmup is None:
        return WARMUP[preset]
    if isinstance(warmup, bool) or not isinstance(warmup, (int, np.integer)):
        raise TypeError(
            f"warmup must be a whole number of rows, got {warmup!r}. A share of the "
            "series would move whenever rows are added, and with it every fill."
        )
    if warmup < FEWEST[preset]:
        raise ValueError(
            f"preset={preset!r} needs warmup >= {FEWEST[preset]}, got {warmup}"
        )
    return int(warmup)
