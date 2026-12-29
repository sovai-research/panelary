"""PyraMonitor: has the stream changed? Decided row by row, from the past only."""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary.pyra._array import matrix
from panelary.pyra._detect._rolling import rolling_mean, rolling_moments
from panelary.pyra._detect._surprise import Surprise

#: Fewest rows the monitor can learn from.
MIN_HISTORY = 32


def _peaks(score: np.ndarray, width: int) -> tuple[np.ndarray, float, float]:
    """Highest score per block, their median and their interquartile range."""
    # Neighbouring scores share rows, so single rows are not separate trials.
    peaks = np.maximum.reduceat(score, np.arange(0, len(score), width))
    low, mid, high = np.quantile(peaks, [0.25, 0.5, 0.75])
    return peaks, float(mid), float(high - low)


def _shuffled(z: np.ndarray) -> np.ndarray:
    """The history with random phases: same rhythm and links, but no changes."""
    coef = np.fft.rfft(z, axis=0)
    phase = np.exp(2j * np.pi * np.random.default_rng(716).random(len(coef)))
    phase[0] = 1
    if not len(z) % 2:
        phase[-1] = 1
    return np.fft.irfft(coef * phase[:, None], n=len(z), axis=0)


def _level_contrast(z: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Change in level and spread between two adjacent windows of ``w`` rows."""
    loc, sd = rolling_moments(z, w)
    a, b, s, t = loc[:-w], loc[w:], sd[:-w], sd[w:]
    contrast = ((a - b) ** 2 + (s - t) ** 2) / (1 / w + s * s + t * t)
    return sd, np.sqrt(contrast.mean(1))


def _level_limit(z: np.ndarray, w: int, score: np.ndarray, sd: np.ndarray) -> float:
    """The contrast that the history itself does not reach by chance."""
    peaks, mid, spread = _peaks(score, w)
    limit = max(0.25, mid + (3.0 if mid > 0.75 else 1.0) * spread)
    if np.median(sd) > 0.65:
        limit = max(limit, float(np.quantile(peaks, 0.95)))
    steps = np.diff(z, axis=0)
    square = np.mean(steps * steps, axis=0)
    tails = np.mean(steps**4, axis=0) / np.maximum(square**2, 1.0e-12)
    if np.median(tails) < 4.5:
        # Only when sudden shocks do not dominate the steps.
        loc, sd = rolling_moments(_shuffled(z), w)
        gap = (loc[w:] - loc[:-w]) ** 2 + (sd[w:] - sd[:-w]) ** 2
        chance = np.sqrt((gap / (1 / w + sd[w:] ** 2 + sd[:-w] ** 2)).mean(1))
        limit = max(limit, 1.0, 1.1 * float(chance.max()))
    return float(limit)


def _noise_floors(z: np.ndarray, w: int, width: int) -> tuple[float, float]:
    """Higher limits for a rough history, where chance alone moves the means."""
    if np.median(np.mean(np.diff(z, axis=0) ** 2, axis=0)) < 1:
        return 0.0, 0.0
    # Channels that move together count as fewer. 32 of them are enough.
    sample = z[:, :: max(1, (z.shape[1] + 31) // 32)]
    gram = sample.T @ sample
    share = float(np.sqrt(np.sum(gram * gram)) / max(np.trace(gram), 1e-12))
    return (1.2 + 3.5 * share) / np.sqrt(w), (1.2 + 3.7 * share) / np.sqrt(width)


def _rows(x: Any) -> np.ndarray:
    # NumPy adds in another order in another memory layout: always use one.
    return np.ascontiguousarray(matrix(x))


class _Crossing:
    """A smoothed score over the larger of a fixed limit and its recent size."""

    def __init__(
        self, scores: np.ndarray, width: int, limit: float, factor: float
    ) -> None:
        self.half = width // 2
        self.limit = limit
        self.factor = factor
        self.raw = scores[-(self.half - 1) :].copy()
        q = rolling_mean(scores, self.half)
        self.span = min(16 * width, len(q))
        self.squared = (q[len(q) - self.span + 1 :] ** 2).copy()
        recent = factor * np.sqrt(rolling_mean(q[-self.span :] ** 2, self.span)[0])
        self.above = bool(q[-1] > max(limit, recent))

    def update(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = np.concatenate((self.raw, scores))
        self.raw = raw[-(self.half - 1) :].copy()
        q = rolling_mean(raw, self.half)
        squared = np.concatenate((self.squared, q * q))
        self.squared = squared[len(q) :].copy()
        recent = self.factor * np.sqrt(rolling_mean(squared, self.span))
        ratio = q / np.maximum(self.limit, recent)
        rising = ratio > 1
        before, self.above = self.above, bool(rising[-1])
        rising[1:] &= ~rising[:-1]
        rising[0] &= not before
        return ratio, rising


class PyraMonitor:
    """Watch a stream and raise an alarm when it changes.

    Learn the usual behaviour from a first stretch with :meth:`fit`, then pass
    new rows to :meth:`update` as they arrive, one or many at a time. It looks
    for a lasting change in level, in spread or in how much the readings move.
    Several channels are watched together and share one alarm.

    Attributes
    ----------
    window_ : int
        Rows in each of the two windows compared, set by the history length.
    cooldown_ : int
        Fewest rows from one alarm to the next.
    regime_delay_ : int
        Rows from an alarm until the new state has a number.
    anomaly_limit_ : float
        Score above which a single reading is flagged. Only with
        ``anomaly=True``.

    Notes
    -----
    **Leak-safety.** Point in time. Each row's output uses that row and the ones
    before it, and later rows never change it. All limits are fixed by
    :meth:`fit`. Row by row, in batches or in one call: the output is the same.
    An alarm carries the row at which it was raised, which is later than the
    change itself, and is not moved back afterwards.

    Two windows slide along the stream side by side. The first measure compares
    their level and spread, the second how much the readings move from row to
    row. An alarm needs a measure to rise above both a limit learned from the
    history and its own recent size. The second measure follows work on change
    detection from local wavelet power (Cho and Fryzlewicz, 2016). The limits
    are rules of thumb and guarantee no false alarm rate. This is the setting of
    the small trial at https://nogpu.ai/algorithms, where the first fifth of each
    recording was the history.

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraMonitor
    >>> x = np.random.default_rng(1).normal(size=1000)
    >>> x[700:] += 4                             # the level shifts at row 700
    >>> monitor = PyraMonitor().fit(x[:400])
    >>> out = monitor.update(x[400:])
    >>> alarm_rows = 400 + np.flatnonzero(out["alarm"])
    >>> bool(len(alarm_rows) == 1 and 700 <= alarm_rows[0] < 720)
    True
    """

    window_: int
    cooldown_: int
    regime_delay_: int
    anomaly_limit_: float

    def __init__(self) -> None:
        self._channels = 0

    def fit(self, history: Any, *, anomaly: bool = False) -> PyraMonitor:
        """Learn the usual behaviour and start the stream after it.

        Parameters
        ----------
        history : array_like
            At least 32 rows in time order, one column per channel, without
            missing values. It should hold ordinary behaviour only. A longer
            history gives wider windows: steadier, but slower to react.
        anomaly : bool, default False
            Also score each single reading by how far it is from the usual level
            and from a one-step forecast. This leaves the alarms as they are.

        Returns
        -------
        PyraMonitor
            This model.
        """
        x = _rows(history)
        if len(x) < MIN_HISTORY:
            raise ValueError(
                f"The history needs at least {MIN_HISTORY} rows, got {len(x)}"
            )
        self._channels = x.shape[1]
        w = self.window_ = max(4, int(np.sqrt(len(x)) / 2))
        wide = self._wide = min(4 * w, len(x) // 3)
        self.cooldown_ = 5 * w
        self.regime_delay_ = 2 * w
        self._centre = x.mean(0)
        self._scale = np.maximum(x.std(0), 1.0e-8)
        z = self._standardize(x)
        sd, level = _level_contrast(z, w)
        level = level[1:]
        # The recent rows that the next update needs.
        self._raw_tail = x[-2 * wide :].copy()
        self._tail = z[-2 * w :].copy()

        steps = abs(np.diff(x, axis=0)).mean(0)
        self._step = np.maximum(steps, 1e-12)
        self._step_floor = np.maximum(0.05 * steps, 1e-12)
        floor, motion_floor = _noise_floors(z, w, wide)

        # Smoothing lowers the peaks of the history: lower the limit with them.
        shrink = rolling_mean(level, w // 2).max() / max(level.max(), 1e-8)
        limit = _level_limit(z, w, level, sd) * float(np.sqrt(shrink))
        self._level = _Crossing(level, w, max(0.25, floor, limit), 1.5)

        # A slower look at the mean, only if every channel is close to noise.
        # Slow drift in a single channel would dominate it otherwise.
        self._slow: _Crossing | None = None
        if floor and np.all(np.mean(np.diff(z, axis=0) ** 2, axis=0) >= 1):
            self._slow_tail = z[-6 * w :].copy()
            self._slow = _Crossing(
                self._mean_contrast(z), w, floor / float(np.sqrt(3)), 1.5
            )

        motion = self._motion_contrast(x)
        _, mid, spread = _peaks(motion, wide)
        self._motion_limit = max(0.55, motion_floor, mid + 3 * spread)
        self._motion = _Crossing(motion / self._motion_limit, w, 1.0, 2.0)

        self._seen = len(x)
        self._last = -self.cooldown_
        self._due: int | None = None
        self._regime = 0
        self._regimes = [self._describe(x, z)]

        self._surprise: list[Surprise] = []
        if anomaly:
            self._surprise = [Surprise(channel) for channel in x.T]
            usual = np.maximum.reduce([m.calibration for m in self._surprise])
            self.anomaly_limit_ = max(float(np.quantile(usual, 0.995)), 3.0)
        return self

    def update(self, x: Any) -> dict[str, np.ndarray]:
        """Take the next rows and decide on each of them.

        Parameters
        ----------
        x : array_like
            The rows that follow the ones already seen, one column per channel.
            For a single row of several channels pass shape ``(1, channels)``.

        Returns
        -------
        dict of numpy.ndarray
            One value per row:

            ``alarm``
                True on the row at which a change is called.
            ``alarm_score``
                The larger of the next two. Above 1 is beyond the limit. An
                alarm is the first row above 1, outside the cooldown.
            ``level_score``, ``activity_score``
                Change in level or spread, and change in movement.
            ``regime``
                Number of the current state, from 0. A state that comes back can
                get its old number. It is updated ``regime_delay_`` rows after
                an alarm, once the new state has settled.
            ``regime_pending``
                True while a new number is still to come.
            ``anomaly_score``, ``anomaly``
                Only with ``fit(..., anomaly=True)``: how surprising this single
                reading is, and whether that is above ``anomaly_limit_``.
        """
        if not self._channels:
            raise RuntimeError("Call fit before update")
        x = _rows(x)
        if x.shape[1] != self._channels:
            raise ValueError(f"Fitted on {self._channels} channels, got {x.shape[1]}")
        # Bounds the working memory. The answer does not depend on it.
        block = max(1, 2_000_000 // self._channels)
        if len(x) > block:
            some = [self.update(x[i : i + block]) for i in range(0, len(x), block)]
            return {k: np.concatenate([part[k] for part in some]) for k in some[0]}

        w, n = self.window_, len(x)
        raw = np.vstack((self._raw_tail, x))
        z = np.vstack((self._tail, self._standardize(x)))
        self._raw_tail = raw[-len(self._raw_tail) :].copy()
        self._tail = z[-len(self._tail) :].copy()

        level, alarm = self._level.update(_level_contrast(z, w)[1][1:])
        motion, moved = self._motion.update(
            self._motion_contrast(raw) / self._motion_limit
        )
        if self._slow is not None:
            slow = np.vstack((self._slow_tail, z[-n:]))
            self._slow_tail = slow[-len(self._slow_tail) :].copy()
            drift, drifted = self._slow.update(self._mean_contrast(slow)[1:])
            level = np.maximum(level, drift)
            alarm |= drifted
        alarm |= moved
        regime, pending = self._follow(alarm, raw, z)
        self._seen += n
        out = {
            "alarm": alarm,
            "alarm_score": np.maximum(level, motion),
            "level_score": level,
            "activity_score": motion,
            "regime": regime,
            "regime_pending": pending,
        }
        if self._surprise:
            odd = np.zeros(n)
            for j, model in enumerate(self._surprise):
                np.maximum(odd, model.update(x[:, j]), out=odd)
            out |= {"anomaly_score": odd, "anomaly": odd > self.anomaly_limit_}
        return out

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self._centre) / self._scale, -10.0, 10.0)

    def _mean_contrast(self, z: np.ndarray) -> np.ndarray:
        """Change in level between two adjacent windows of three times the width."""
        w = 3 * self.window_
        loc, sd = rolling_moments(z, w)
        contrast = (loc[w:] - loc[:-w]) ** 2 / (1 / w + sd[w:] ** 2 + sd[:-w] ** 2)
        return np.sqrt(contrast.mean(1))

    def _motion_contrast(self, x: np.ndarray) -> np.ndarray:
        """Change in the typical step from row to row, on a log scale."""
        steps = rolling_mean(abs(np.diff(x, axis=0)), self._wide)
        energy = np.log(steps + self._step_floor)
        delta = energy[self._wide :] - energy[: -self._wide]
        return np.sqrt(np.mean(delta * delta, axis=1))

    def _describe(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Level, spread and movement of the last window, to recognise a state."""
        w = self.window_
        # Newest row first, so the sums do not depend on the batch.
        window = z[-w:][::-1]
        steps = abs(np.diff(x[-w - 1 :], axis=0))[::-1].mean(0)
        return np.concatenate(
            (
                window.mean(0),
                np.log(0.05 + window.std(0)),
                np.log(0.05 + steps / self._step),
            )
        )

    def _follow(
        self, alarm: np.ndarray, raw: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply the cooldown to ``alarm`` and number the states."""
        n = len(alarm)
        regime = np.empty(n, int)
        pending = np.zeros(n, bool)
        # The cooldown is longer than the delay, so at most one number is due
        # when a batch ends.
        due = [] if self._due is None else [self._due]
        for i in np.flatnonzero(alarm).tolist():
            now = self._seen + i
            if now - self._last < self.cooldown_:
                alarm[i] = False
                continue
            self._last = now
            due.append(now + self.regime_delay_)
        self._due = None
        start = 0
        for row in due:
            i = row - self._seen
            pending[max(0, i - self.regime_delay_) : i] = True
            if i >= n:
                self._due = row
                break
            regime[start:i] = self._regime
            self._identify(
                self._describe(
                    raw[: 2 * self._wide + i + 1], z[: 2 * self.window_ + i + 1]
                )
            )
            start = i
        regime[start:] = self._regime
        return regime, pending

    def _identify(self, state: np.ndarray) -> None:
        """Move to the nearest earlier state, or to a new one if none is near."""
        away = np.mean((np.asarray(self._regimes) - state) ** 2, axis=1)
        away[self._regime] = np.inf
        nearest = int(away.argmin())
        if away[nearest] > 0.5:
            nearest = len(self._regimes)
            self._regimes.append(state)
        self._regime = nearest
