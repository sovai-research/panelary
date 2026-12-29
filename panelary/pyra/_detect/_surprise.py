"""How surprising is each new reading of one channel, given the past only?"""

from __future__ import annotations

import numpy as np

from panelary.pyra._detect._rolling import doubling_means


def _centre(v: np.ndarray) -> tuple[float, float]:
    lo, mid, hi = np.quantile(v, [0.1, 0.5, 0.9])
    return float(mid), float(max(hi - lo, 0.3 * v.std(), 1e-8))


def _away(v: np.ndarray, normal: tuple[float, float]) -> np.ndarray:
    return abs((v - normal[0]) / normal[1])


def _missed(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Error of the one-step forecast from the ``len(weights)`` rows before."""
    k = len(weights)
    windows = np.lib.stride_tricks.sliding_window_view(x, k + 1)
    return abs(x[k:] - np.einsum("ij,j->i", windows[:, :-1], weights))


class Surprise:
    """Distance from the usual level plus one-step forecast error.

    Both are judged at the reading itself and as means over the last 4, 16 and
    64 rows. All scales are fixed when the object is made.
    """

    def __init__(self, history: np.ndarray) -> None:
        n = len(history)
        self.centre = history.mean()
        self.scale = max(history.std(), 1.0e-10)
        z = (history - self.centre) / self.scale
        lag = min(32, n // 8)
        windows = np.lib.stride_tricks.sliding_window_view(z, lag + 1)
        x = windows[:, :-1].copy()
        self.weights = np.linalg.solve(
            x.T @ x + 1.0e-4 * len(x) * np.eye(lag), x.T @ z[lag:]
        )
        error = np.pad(_missed(z, self.weights), (lag, 0))
        self.widths = tuple(w for w in (4, 16, 64) if w < n // 3)
        keep = self.widths[-1] - 1
        self.normal = [_centre(z), _centre(error)]
        self.normal_mean: dict[tuple[int, int], tuple[float, float]] = {}
        #: The score of each history row, to set the alarm limit.
        self.calibration = np.zeros(n)
        for j, seq in enumerate((z, error)):
            peak = np.zeros(n)
            self.calibration += _away(seq, self.normal[j])
            for w, mean in doubling_means(np.pad(seq, (keep, 0)), self.widths):
                self.normal_mean[j, w] = _centre(mean[-n:])
                np.maximum(peak, _away(mean[-n:], self.normal_mean[j, w]), out=peak)
            self.calibration += peak
        self._readings = z[-max(lag, keep) :].copy()
        self._errors = error[-keep:].copy()

    def update(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        z = np.concatenate((self._readings, (x - self.centre) / self.scale))
        error = _missed(z[-n - len(self.weights) :], self.weights)
        errors = np.concatenate((self._errors, error))
        self._readings = z[-len(self._readings) :].copy()
        self._errors = errors[-len(self._errors) :].copy()
        total = np.zeros(n)
        for j, seq in enumerate((z, errors)):
            total += _away(seq[-n:], self.normal[j])
            peak = np.zeros(n)
            for w, mean in doubling_means(seq, self.widths):
                np.maximum(peak, _away(mean[-n:], self.normal_mean[j, w]), out=peak)
            total += peak
        return total
