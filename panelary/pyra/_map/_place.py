"""Place new rows on a finished map without moving it."""

from __future__ import annotations

import numpy as np

from panelary.pyra._map._forces import F32, cover, place, potential, push, spectrum
from panelary.pyra._map._graph import density_scale, typical_radius
from panelary.pyra._map._neighbours import nearest_to

ALPHA = 1.5


class FrozenMap:
    """Everything a new row needs from the fit. Never changed afterwards."""

    def __init__(self, z: np.ndarray, y: np.ndarray, radius: np.ndarray, k: int):
        self.z, self.y, self.k = z, y.astype(np.float64), k
        self.typical = typical_radius(radius)
        self.scale = density_scale(radius, self.typical)
        self.grid = cover(self.y, 0.5)
        at = place(self.y, self.grid)
        kernel = spectrum(self.grid.fft, self.grid.step, ALPHA)
        self.field, total = potential(self.grid, at, None, kernel)
        self.strength = len(y) / (total - len(y))

    def place(self, z: np.ndarray) -> np.ndarray:
        """Positions of the projected rows ``z``, each found on its own.

        A row starts at its nearest neighbour and takes 60 of the fit's own steps:
        pulled by its ``k`` neighbours, pushed by the frozen field of the map.
        """
        idx, dist = nearest_to(self.z, z, self.k)
        own = density_scale(dist.mean(1), self.typical)
        weight = (own[:, None] + self.scale[idx]) / (2.0 * self.scale.mean() * self.k)
        anchor = self.y[idx]
        y = anchor[:, 0].copy()
        move, gain = np.zeros_like(y), np.ones_like(y)
        for _ in range(60):
            gap = y[:, None, :] - anchor
            pull = weight / (1.0 + (gap * gap).sum(2) / ALPHA)
            force = push(self.grid, place(y, self.grid), self.field) * self.strength
            slope = 4.0 * ((pull[:, :, None] * gap).sum(1) - force)
            same = np.sign(slope) == np.sign(move)
            gain = np.maximum(np.where(same, gain * 0.8, gain + 0.2), 0.01)
            move = 0.8 * move - gain * slope
            y = y + move
        return y.astype(F32)
