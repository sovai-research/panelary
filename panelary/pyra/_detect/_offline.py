"""PyraDetect: how odd is each reading of a finished recording?"""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary.pyra._array import matrix
from panelary.pyra._detect._blind import score_blind
from panelary.pyra._detect._reference import PARTS, Reference

#: Fewest rows that can be scored or serve as the normal stretch.
MIN_ROWS = 40


class PyraDetect:
    """Score how odd each reading of a finished recording is.

    Tell it which stretch is normal with :meth:`fit` if you can: it then learns
    what normal windows look like and marks what strays from them. Without
    :meth:`fit` it compares the recording with itself, which finds rare events
    but is much weaker. Both ways are measured at https://nogpu.ai/d/ad.

    A score ranks the readings of one recording: higher is odder. It is not a
    probability and has no built-in limit. Several channels are scored one by
    one, and the highest score wins at each row.

    Attributes
    ----------
    scores_ : numpy.ndarray
        The scores of the last recording.
    channels_ : numpy.ndarray
        The channel that gave each score.
    widths_ : numpy.ndarray
        The window width, in rows, in which each reading stood out most.
    periods_ : list of int
        The cycle found in each channel, in rows. 1 means none.

    Notes
    -----
    **Leak-safety.** Offline only. Every score depends on the whole recording,
    later rows included: the scale of the scores, the search for a cycle and the
    windows around a reading all look ahead. Never use a score as a feature for
    forecasting. For decisions as rows arrive use :class:`PyraMonitor`.

    The normal stretch is described by windows of several widths, each reduced
    to its level, spread, range and movement. A window's score is its distance
    to the nearest normal window, with the overlap between those numbers
    removed. Evidence of single spikes, of a broken cycle and of longer events
    is added.

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraDetect
    >>> rng = np.random.default_rng(0)
    >>> x = np.sin(np.arange(600) / 8) + rng.normal(0, 0.1, 600)
    >>> x[450:470] = 0.0                       # the machine stalls
    >>> model = PyraDetect().fit(x[:300])      # the first 300 rows are normal
    >>> scores = model.score_offline(x)
    >>> bool(440 <= scores.argmax() < 480)
    True
    """

    scores_: np.ndarray
    channels_: np.ndarray
    widths_: np.ndarray
    periods_: list[int]

    def __init__(self) -> None:
        self._reference: list[Reference] | None = None
        self._parts: np.ndarray | None = None

    def fit(self, normal: Any) -> PyraDetect:
        """Learn what normal looks like.

        Parameters
        ----------
        normal : array_like
            At least 40 rows, one column per channel, without missing values.
            Longer is better, and it should hold several full cycles.

        Returns
        -------
        PyraDetect
            This model.
        """
        x = _recording(normal, "The normal stretch")
        self._reference = [Reference(channel) for channel in x.T]
        self._parts = None
        return self

    def score_offline(self, x: Any) -> np.ndarray:
        """Score every reading of a finished recording.

        Parameters
        ----------
        x : array_like
            At least 40 rows in time order, one column per channel, without
            missing values. After :meth:`fit`, pass the full recording with the
            normal stretch at its start, or a recording that begins at the same
            point of the cycle.

        Returns
        -------
        numpy.ndarray
            One score per row. Higher is odder.
        """
        x = _recording(x, "The recording")
        if self._reference is not None and x.shape[1] != len(self._reference):
            raise ValueError(
                f"Fitted on {len(self._reference)} channels, got {x.shape[1]}"
            )
        best = np.full(len(x), -np.inf)
        self.channels_ = np.zeros(len(x), int)
        self.widths_ = np.zeros(len(x), int)
        self.periods_ = []
        for j, channel in enumerate(x.T):
            if self._reference is None:
                score, widths, period, parts = score_blind(channel)
            else:
                score, widths, parts = self._reference[j].score(channel)
                period = self._reference[j].period
            if j == 0:
                self._parts = np.empty(parts.shape)
            assert self._parts is not None
            wins = score > best
            best[wins] = score[wins]
            self._parts[wins] = parts[wins]
            self.channels_[wins] = j
            self.widths_[wins] = widths[wins]
            self.periods_.append(period)
        self.scores_ = best
        return best.copy()

    def explain(self, i: int) -> dict[str, float | int]:
        """What the score of row ``i`` is made of.

        Returns
        -------
        dict
            ``score``, the ``channel`` and window ``width`` behind it, and the
            parts that add up to it. After :meth:`fit` the parts are
            ``novelty`` (distance from normal windows), ``background`` (the
            same score without a normal stretch), ``normalization``,
            ``impulse`` (a single spike), ``cycle`` (a broken cycle) and
            ``persistence`` (a longer event). Without it they are
            ``level_motion``, ``point`` and ``spectrum``.
        """
        if self._parts is None:
            raise RuntimeError("Call score_offline before explain")
        told = self._parts.shape[1] == len(PARTS)
        names = PARTS if told else ("level_motion", "point", "spectrum")
        return {
            "score": float(self.scores_[i]),
            "channel": int(self.channels_[i]),
            "width": int(self.widths_[i]),
            **{k: float(v) for k, v in zip(names, self._parts[i], strict=True)},
        }


def _recording(x: Any, what: str) -> np.ndarray:
    x = matrix(x)
    if len(x) < MIN_ROWS:
        raise ValueError(f"{what} needs at least {MIN_ROWS} rows, got {len(x)}")
    return x
