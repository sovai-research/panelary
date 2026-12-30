"""What to try on a panel: the cycles, the history kept and the practice windows.

Most of a plan follows from the season the caller names and from one search of the
data (:func:`next_cycle`). The rest is :data:`_TUNED`, a small table of hand-set
choices for the horizons and seasons of the M4 forecasting competition (yearly,
quarterly, monthly, weekly, daily and hourly series). They were chosen by
backtests on the training part of a sample of the M4 series, and the yearly
rows also on the M3 and tourism competition series. The table holds settings
only: no data, and no weights fitted to those series. It applies when horizon
*and* season both match a row, and to nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

KEEP = 2000  # rows of history used per series
WEEKS = 365.25 / 7  # weeks in a year
MIN_LAGS = 6  # the ridge regression looks back at least this far


@dataclass(frozen=True)
class Plan:
    """Every choice made before a model is fitted."""

    cycles: tuple[int, ...]  # season lengths for the seasonal members
    figures: tuple[float, ...]  # season lengths the front end may take out
    extra: tuple[int, ...] = ()  # cycles the data show, when they differ
    keep: int = KEEP
    windows: int = 2  # practice windows behind each forecast
    lags: int = MIN_LAGS
    shrink: float = 1.0  # how hard a weak seasonal figure is pulled to zero
    trends: tuple[str, ...] = ("drift_log",)
    holt_winters: bool = False


_SHORT = Plan((), (), windows=3, trends=("drift_log", "median_drift_log"))
_TUNED = {
    # (horizon, season)
    (4, 1): _SHORT,
    (6, 1): replace(_SHORT, trends=("shrunk_drift_log", "median_drift_log")),
    (8, 4): Plan(
        (4,),
        (4,),
        keep=160,
        shrink=2.0,
        trends=("ar1_drift_log", "shrunk_drift_log"),
    ),
    (18, 12): Plan((12,), (12,), keep=240, shrink=2.0, holt_winters=True),
    (13, 1): Plan((52,), (WEEKS,), keep=1040),
    (14, 1): Plan((7,), (), keep=1000),
    (48, 24): Plan((24, 168), (24, 168)),
}


def make_plan(xs: list[np.ndarray], h: int, m: int, ends: np.ndarray | None) -> Plan:
    """The plan for one panel, frozen for every practice window."""
    plan = _TUNED.get((h, m))
    if plan is None:
        plan = Plan((m,), (m,)) if m > 1 else Plan((), ())
    base = m if m > 1 else (plan.cycles[0] if plan.cycles else 1)
    plan = replace(plan, lags=max(base, MIN_LAGS))
    if m > 1:
        found = next_cycle([x[-plan.keep :] for x in common_part(xs, ends)], m)
        seen = (m, found) if found else (m,)
        if seen != plan.cycles:
            plan = replace(plan, extra=seen)
    return plan


def common_part(xs: list[np.ndarray], ends: np.ndarray | None) -> list[np.ndarray]:
    """Each history up to the panel's earliest last date.

    A choice made for the whole panel may read nothing later, or a series that
    ends early would be forecast with later data.
    """
    if ends is None:
        return xs
    late = ends - ends.min()
    return [x[: max(len(x) - int(k), 0)] for x, k in zip(xs, late, strict=True)]


def _variogram(xs: list[np.ndarray], base: int, count: int) -> np.ndarray:
    """Mean squared change over 1, 2, ..., ``count`` cycles of ``base`` steps.

    All lags come from one FFT over the padded panel. NaN where a series is
    shorter than the lag.
    """
    n = np.array([len(x) for x in xs])
    size = int(n.max())
    dev = np.zeros((len(xs), size))
    for i, x in enumerate(xs):
        dev[i, : n[i]] = x - x.mean()
    nfft = 1 << int(2 * size - 1).bit_length()
    spec = np.fft.rfft(dev, nfft, axis=1)
    auto = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, nfft, axis=1)
    run = np.concatenate([np.zeros((len(xs), 1)), np.cumsum(dev * dev, 1)], 1)
    lags = base * np.arange(1, count + 1)
    lag = np.minimum(lags, size)[None, :]
    rows, length = np.arange(len(xs))[:, None], n[:, None]
    late = run[rows, np.minimum(length, size)] - run[rows, np.minimum(lag, length)]
    early = run[rows, np.clip(length - lag, 0, size)]
    cross = auto[:, np.minimum(lags, nfft - 1)]
    out = (late + early - 2.0 * cross) / np.maximum(length - lag, 1)
    out[lags[None, :] >= length] = np.nan
    return out


def next_cycle(xs: list[np.ndarray], base: int) -> int | None:
    """The next longer cycle above ``base`` that most of the panel shows.

    A cycle of ``k * base`` steps makes the variogram dip at ``k``: values that
    far apart are closer than values one ``base`` more or less apart. The
    deepest dip of the median series wins, reduced to its shortest divisor
    that also dips. A cycle counts only if it fits three times into the history
    of more than half the series.
    """
    xs = [x for x in xs if len(x) >= 6 * base and x.max() > x.min()]
    if not xs:
        return None
    fits = np.array([len(x) // 3 for x in xs]) // base
    top = int(fits.max())
    if top < 2:
        return None
    vario = _variogram(xs, base, top + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        level = np.log(vario / vario[:, :1])
    dip = np.full(top + 1, -np.inf)
    for k in range(2, top + 1):
        use = (fits >= k) & np.isfinite(level[:, k - 2 : k + 1]).all(1)
        if use.sum() > len(xs) / 2.0:
            before, at, after = (
                float(np.median(level[use, j])) for j in (k - 2, k - 1, k)
            )
            dip[k] = min(before, after) - at
    k = int(np.argmax(dip))
    if not dip[k] > 0:
        return None
    return base * min(j for j in range(2, k + 1) if k % j == 0 and dip[j] > 0)
