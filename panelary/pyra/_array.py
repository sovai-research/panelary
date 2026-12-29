"""Two small array helpers the signal models share."""

from __future__ import annotations

from typing import Any

import numpy as np


def matrix(x: Any, *, finite: bool = True) -> np.ndarray:
    """``x`` as a float64 ``(time, channel)`` matrix, checked."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("Expected a nonempty time by channel matrix")
    if finite and not np.isfinite(x).all():
        raise ValueError(
            "Time series must be finite. Impute missing observations first."
        )
    return x


def prefix(x: np.ndarray) -> np.ndarray:
    """Running totals along time, with a leading row of zeros."""
    out = np.empty((len(x) + 1, *x.shape[1:]))
    out[0] = 0
    np.cumsum(x, axis=0, out=out[1:])
    return out
