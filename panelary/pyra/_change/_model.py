"""The change model: which split a recording gets, and what it returns."""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary.pyra._array import matrix
from panelary.pyra._change import (
    _contrast,
    _dependence,
    _moments,
    _spectral,
    _steps,
)
from panelary.pyra._change._blocks import is_quiet, movement, unit

#: Fewer rows than this cannot show a change.
MIN_ROWS = 16


class PyraChange:
    """Find where a finished recording changes, and which parts look alike.

    Give it one recording: rows in time order, one column per channel. It finds
    the rows where a new segment starts and numbers the segments, so that a state
    that comes back gets its old number. There is nothing to tune, and no need to
    say how many changes to expect.

    How it splits depends on the recording. Several channels that keep moving are
    split by their level, movement and spread. Several channels that hold still
    and then jump are split at the jumps. One moving channel of 512 to 32,768
    rows is split by its rhythm (short Fourier spectra). The rest get a simpler
    scan over windows of doubling length.

    Parameters
    ----------
    dependence : bool, default False
        Also look for channels whose level and spread stay put while the link
        between them flips from strongly positive to strongly negative. Only
        channels at most 15 columns apart are compared, over at least 256 rows.

    Attributes
    ----------
    changes_ : ndarray of int
        First row of every new segment, in order. Empty when nothing changes.
    states_ : ndarray of int, shape (n_rows,)
        The state of every row, numbered from 0 in order of appearance. Two
        neighbouring segments can share a state.
    strength_ : ndarray of float
        How clear each change is. Compare changes within one recording only: the
        scale depends on ``params_["mode"]`` and it is not a probability.
    params_ : dict
        ``mode`` names the split that was used: ``"moments"``, ``"steps"``,
        ``"spectral"`` or ``"contrast"``. ``step`` is its grid in rows.

    Leak-safety
    -----------
    **Not point in time.** A change is placed with rows from both sides of it, and
    new rows can move, add or remove earlier changes. Use it to study a finished
    recording, never to make a feature for a forecast or an alert.
    :func:`~panelary.pyra.monitor` watches a stream as it arrives.

    Notes
    -----
    With **one** channel that moves from row to row, the model compares rhythm
    and shape and can miss a plain shift in level, however large. Give it a second
    column to see level and spread as well, such as the absolute value. On short,
    noisy single channels it often reports changes that are not there.

    With **many** channels their evidence is averaged, so a change in one of twenty
    goes unseen. Pass the channels that should show it.

    The defaults are the settings measured at https://nogpu.ai/d/cpd.

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraChange
    >>> x = np.random.default_rng(0).normal(size=(3000, 3))
    >>> x[1000:2000] += 4  # a level that comes, and goes again
    >>> model = PyraChange().fit(x)
    >>> model.changes_
    array([1000, 2000])
    >>> model.states_[[0, 1500, 2500]]
    array([0, 1, 0])
    """

    changes_: np.ndarray
    states_: np.ndarray
    strength_: np.ndarray
    params_: dict[str, Any]

    def __init__(self, *, dependence: bool = False) -> None:
        self.dependence = dependence

    def __repr__(self) -> str:
        return f"PyraChange(dependence={self.dependence})"

    def fit(self, x: Any) -> PyraChange:
        """Split one recording.

        Parameters
        ----------
        x : array-like, shape (n_rows,) or (n_rows, n_channels)
            At least 16 rows, in time order and evenly spaced. Missing values are
            refused: fill them first, for example with
            :func:`~panelary.pyra.impute`.

        Returns
        -------
        PyraChange
            The fitted model itself.
        """
        # One memory layout, so that the last digits never depend on the container.
        x = np.ascontiguousarray(matrix(x))
        if len(x) < MIN_ROWS:
            raise ValueError(
                f"PyraChange needs at least {MIN_ROWS} rows, got {len(x)}. "
                "Rows are time and columns are channels."
            )
        mode, step, split = self._split(unit(x))
        self.changes_, labels, self._width, self.strength_ = split
        self._labels = labels
        self.states_ = np.repeat(labels, np.diff(np.r_[0, self.changes_, len(x)]))
        self.params_ = {"mode": mode, "step": step}
        return self

    def _split(self, x: np.ndarray) -> tuple[str, int, tuple[np.ndarray, ...]]:
        n, d = x.shape
        shortest, longest = _spectral.ROWS
        if d == 1 and shortest <= n <= longest:
            split = _spectral.split(x)
            if split is not None:
                return "spectral", _spectral.STEP, split
        step = max(2, int(np.sqrt(n) / 8))
        if self.dependence and _dependence.flips(x):
            links = _dependence.products(x, step)
            # Twice, so that the links outweigh level and spread.
            extra = np.column_stack((links, links))
            return "contrast", step, _contrast.split(x, step, extra)
        if d > 1:
            move, scale = movement(x, step)
            if is_quiet(move):
                return "steps", step, _steps.split(x, scale, step)
            if n > 16 * step:
                return "moments", 2 * step, _moments.split(x, 2 * step)
        return "contrast", step, _contrast.split(x, step)

    def explain(self) -> list[dict[str, Any]]:
        """One record per change: where, how clear, and between which states.

        ``width`` is how many rows on each side were compared to place it.
        """
        return [
            {
                "index": int(index),
                "strength": float(self.strength_[i]),
                "width": int(self._width[i]),
                "before": int(self._labels[i]),
                "after": int(self._labels[i + 1]),
            }
            for i, index in enumerate(self.changes_)
        ]
