"""Score one channel against a stretch of it that is known to be normal."""

from __future__ import annotations

import numpy as np

from panelary.pyra._detect._blind import find_period, score_blind

#: What :meth:`Reference.score` adds up, in this order.
PARTS = (
    "novelty",
    "background",
    "normalization",
    "impulse",
    "cycle",
    "persistence",
)

#: Examples of normal kept per window width.
_EXAMPLES = 32


def _robust(x: np.ndarray) -> np.ndarray:
    lo, mid, hi = np.quantile(x[:: max(1, len(x) // 2048)], [0.25, 0.5, 0.75])
    return (x - mid) / max(hi - lo, 1e-9)


def _stride(width: int) -> int:
    return max(1, width // 4)


def _describe(x: np.ndarray, width: int) -> np.ndarray:
    """Nine numbers per window: level, spread, range and movement."""
    windows = np.lib.stride_tricks.sliding_window_view(x, width)[:: _stride(width)]
    lo = windows.min(1)
    hi = windows.max(1)
    fields = [
        windows.mean(1),
        windows.std(1),
        lo,
        hi,
        hi - lo,
        np.mean(np.abs(np.diff(windows, axis=1)), axis=1),
    ]
    # Typical movement over a short, a medium and a long step. Blocks keep the
    # working memory to about 4 MiB.
    block = max(1, 524288 // width)
    for lag in sorted({1, width // 4, width // 2}):
        feature = np.empty(len(windows))
        for start in range(0, len(windows), block):
            part = windows[start : start + block]
            delta = part[:, lag:] - part[:, :-lag]
            np.square(delta, out=delta)
            feature[start : start + block] = np.sqrt(delta.mean(axis=1))
        fields.append(feature)
    return np.column_stack(fields)


def _distance(x: np.ndarray, examples: np.ndarray) -> np.ndarray:
    """Distance from each row to its nearest example, in blocks of rows."""
    out = np.empty(len(x))
    norms = np.einsum("ij,ij->i", examples, examples)
    for i in range(0, len(x), 4096):
        z = x[i : i + 4096]
        cross = z @ examples.T
        cross *= -2
        cross += norms
        out[i : i + len(z)] = np.sqrt(
            np.maximum(0, np.einsum("ij,ij->i", z, z) + cross.min(1))
        )
    return out


def _mean(x: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average, with the end values repeated outwards."""
    left = w // 2
    a = np.cumsum(np.pad(x, (left + 1, w - 1 - left), mode="edge"))
    return (a[w:] - a[:-w]) / w


def _interpolator(z: np.ndarray) -> tuple[np.ndarray, float]:
    """Weights that guess a reading from up to ten neighbours on each side."""
    k = min(10, len(z) // 8)
    windows = np.lib.stride_tricks.sliding_window_view(z, 2 * k + 1)
    v = windows[:: max(1, len(z) // 4096)].copy()
    y = v[:, k].copy()
    v[:, k] = 1.0
    gram = v.T @ v
    weights = np.linalg.solve(gram + 1e-6 * len(v) * np.eye(len(gram)), v.T @ y)
    bias = float(weights[k])
    weights[k] = -1.0
    return weights, bias


def _local_surprise(r: np.ndarray) -> np.ndarray:
    """``r`` over its local noise, leaving out the reading and its neighbours."""
    around = _mean(r * r, 129)
    near = _mean(r * r, 9)
    noise = np.sqrt(np.maximum(0, (129 * around - 9 * near) / 120))
    return np.minimum(r / np.maximum(noise, max(np.median(r) * 0.25, 1e-8)), 7.0)


def _impulses(z: np.ndarray, model: tuple[np.ndarray, float]) -> np.ndarray:
    """Single readings that their neighbours do not explain."""
    weights, bias = model
    k = len(weights) // 2
    missed = np.pad(abs(np.correlate(z, weights, "valid") + bias), (k, k))
    slope = abs(z - _mean(z, 3))
    sharp = np.minimum(_local_surprise(missed), _local_surprise(slope))
    # Repeated edges are ordinary in a rough or oscillating signal.
    if (sharp > 5).sum() > max(4, len(z) // 2000):
        return np.zeros_like(z)
    return np.maximum(0, sharp - 5)


def _calendar(z: np.ndarray, p: int) -> tuple[np.ndarray, float] | None:
    """The normal cycle and its noise, if the cycle repeats closely."""
    if p < 4:
        return None
    cycles = z[: len(z) - len(z) % p].reshape(-1, p)
    template = np.median(cycles, axis=0)
    err = abs(cycles - template)
    if err.mean() >= 0.25 or np.sqrt(np.mean(err**2)) >= 0.3:
        return None
    return template, float(max(0.04, err.mean()))


def _disruption(z: np.ndarray, calendar: tuple[np.ndarray, float] | None) -> np.ndarray:
    """Distance from the normal cycle, if the recording mostly follows it."""
    if calendar is not None:
        template, noise = calendar
        deviation = abs(z - np.resize(template, len(z)))
        if np.quantile(deviation, 0.75) < 0.25:
            return np.maximum(0, _mean(deviation, len(template) // 2) / noise - 2)
    return np.zeros_like(z)


class Reference:
    """What one channel looks like when nothing is wrong."""

    def __init__(self, x: np.ndarray) -> None:
        self.location = x.mean()
        self.scale = max(x.std(), 1e-8)
        z = (x - self.location) / self.scale
        p = self.period = find_period(z)
        self.calendar = _calendar(z, p)
        self.interpolator = _interpolator(z)
        self.bank: dict[int, tuple[np.ndarray, ...]] = {}
        for w in sorted(i for i in {8, 24, 64, 256, p, 2 * p} if 3 < i <= len(z) // 5):
            f = _describe(z, w)
            centre = f.mean(0)
            scale = np.maximum(f.std(0), 1e-8)
            u = (f - centre) / scale
            # The nine numbers overlap, so measure distance after removing
            # their correlation. The identity term keeps the metric defined.
            cov = (u.T @ u) / len(u)
            whiten = np.linalg.inv(np.linalg.cholesky(cov + np.eye(len(cov)))).T
            examples = u[:: max(1, len(f) // _EXAMPLES)] @ whiten
            self.bank[w] = (centre, scale, whiten, examples)

    def score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score, winning window width and the parts named in :data:`PARTS`."""
        z = (x - self.location) / self.scale
        grid = np.arange(len(x))
        best = np.full(len(x), -np.inf)
        widths = np.zeros(len(x), int)
        for w, (centre, scale, whiten, examples) in self.bank.items():
            if w > len(x) // 2:
                continue
            f = _describe(z, w)
            away = _distance(((f - centre) / scale) @ whiten, examples)
            smooth = np.convolve(away, [0.2] * 5, mode="same")
            centres = np.arange(len(f)) * _stride(w) + (w - 1) / 2
            score = _robust(np.interp(grid, centres, smooth))
            widths[score > best] = w
            np.maximum(best, score, out=best)
        novelty = np.arcsinh(_robust(best))
        background = 0.25 * _robust(score_blind(x)[0])
        impulse = _impulses(z, self.interpolator)
        cycle = _disruption(z, self.calendar)
        core = novelty + background
        shift = _robust(core) - core
        # Rare impulses keep their exact place. Without any, gather evidence of
        # a longer event over one bounded cycle.
        persistence = np.zeros(len(z))
        if not impulse.any():
            span = min(128, max(16, self.period))
            persistence = 0.5 * _robust(_mean(core + shift, span))
        if self.calendar is not None:
            cycle += _mean(cycle, self.period)
        total = core + shift + impulse + cycle + persistence
        parts = (novelty, background, shift, impulse, cycle, persistence)
        return total, widths, np.column_stack(parts)
