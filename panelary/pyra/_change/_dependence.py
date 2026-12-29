"""Changes that show only in how channels move together."""

from __future__ import annotations

import numpy as np


def flips(x: np.ndarray) -> bool:
    """Whether two nearby channels swing between strong positive and negative links.

    Only when level and spread stay put, else the other splits do better.
    """
    if x.shape[1] < 2 or len(x) < 256:
        return False
    width = max(64, len(x) // 16)
    a = x[: len(x) // width * width].reshape(-1, width, x.shape[1])
    overall = np.maximum(x.std(0), 1.0e-10)
    location = a.mean(1).std(0) / overall
    dispersion = a.std(1).std(0) / overall
    if np.max(location + dispersion) > 0.4:
        return False
    z = a - a.mean(1, keepdims=True)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-10)
    for j in range(1, min(16, x.shape[1])):
        c = (z[:, :, :-j] * z[:, :, j:]).sum(1)
        if ((c.min(0) < -0.65) & (c.max(0) > 0.65)).any():
            return True
    return False


def products(x: np.ndarray, step: int) -> np.ndarray:
    """Block means of channel products: every pair if few, else 16 random mixes."""
    d = x.shape[1]
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1.0e-10)
    z = np.clip(z, -4, 4)
    q = min(16, 2 * d)
    if d * (d - 1) // 2 <= q:
        i, j = np.triu_indices(d, 1)
        phi = z[:, i] * z[:, j]
    else:
        rng = np.random.default_rng(924)
        directions = rng.choice([-1.0, 1.0], size=(d, q)) / np.sqrt(d)
        # Without the squares, only products of different channels are left.
        phi = (z @ directions) ** 2 - (z * z).mean(1, keepdims=True)
    start = np.arange(0, len(x), step)
    means = np.add.reduceat(phi, start, axis=0) / np.diff(np.r_[start, len(x)])[:, None]
    return np.clip((means - means.mean(0)) / np.maximum(means.std(0), 0.05), -5.0, 5.0)
