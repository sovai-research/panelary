"""The estimator: a matrix in, a 2-D map out, and new rows placed on it."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from panelary.pyra._map._forces import F32
from panelary.pyra._map._graph import (
    density_scale,
    neighbour_weights,
    perplexity_weights,
    pyramid,
    typical_radius,
)
from panelary.pyra._map._layout import draw
from panelary.pyra._map._neighbours import nearest
from panelary.pyra._map._place import FrozenMap


class _Preset(NamedTuple):
    probes: int  # cells of rows searched for each row's neighbours
    perplexity: float | None  # wider, graded neighbourhoods for the last level
    coarse_grids: bool  # save time on the grids of the upper levels


_PRESETS = {
    "fast-s": _Preset(probes=8, perplexity=None, coarse_grids=True),
    "balanced": _Preset(probes=16, perplexity=30.0, coarse_grids=False),
}


class PyraMap:
    """Draw a 2-D map of complex data: similar rows end up close together.

    A fast, CPU-only relative of t-SNE and UMAP. It settles the overall
    arrangement on a few hundred group centres and then refines it level by
    level down to the single rows, so both the large picture and the close
    neighbours survive.

    Use the class for a plain table, one point per row. To map the entities of
    a panel, use :func:`~panelary.pyra.map`.

    Parameters
    ----------
    preset : {"fast-s", "balanced"}, default "fast-s"
        ``"fast-s"`` is the model measured at `nogpu.ai <https://nogpu.ai/d/dr>`_.
        ``"balanced"`` searches harder for neighbours and refines the rows on 90
        graded neighbours instead of 15 equal ones. It does more work.
    n_neighbors : int, default 15
        How many neighbours hold each row in place. More gives a smoother map
        with less fine detail. Never more than a third of the rows.
    random_state : int, default 0
        Seed. The same data, settings and seed give the same map.

    Attributes
    ----------
    embedding_ : numpy.ndarray of shape (n_rows, 2)
        The map of the fitted rows, float32.

    Notes
    -----
    Columns count in proportion to their spread, so bring columns in different
    units to one scale first. (:func:`~panelary.pyra.map` does this for you.)

    The axes have no meaning and no unit. Read which points are close and which
    groups are near each other, not the coordinates or the empty space.

    Up to 1,024 rows are laid out in one pass with gentler steps, without the
    levels. The measurements at nogpu.ai cover larger sets only.

    **Reproducibility.** On one machine with one set of library versions the
    result repeats exactly. Another processor, NumPy build or number of BLAS
    threads can round differently in the last digit, and because the layout
    grows out of many small steps this can mirror the map or move groups. Fix
    the machine, or store ``embedding_``, when a picture must not change.

    **Leak-safety.** ``fit`` reads all the rows it is given, so a map of the full
    history is not point in time. For a map as of a date, fit on the rows known
    then and place later rows with :meth:`transform`. That never moves the
    fitted points, and a new row's place does not depend on the other new rows.

    References
    ----------
    The method combines t-SNE (van der Maaten and Hinton, 2008) with the
    first-neighbour merging of FINCH (Sarfraz, Sharma and Stiefelhagen, 2019),
    repulsion on a grid (Linderman et al., 2019), heavy-tailed kernels (Kobak et
    al., 2019) and the density term of densMAP (Narayan, Berger and Cho, 2021).

    Examples
    --------
    >>> import numpy as np
    >>> from panelary.pyra import PyraMap
    >>> rng = np.random.default_rng(0)
    >>> centre = rng.normal(size=(3, 20)) * 6
    >>> group = rng.integers(0, 3, 300)
    >>> x = centre[group] + rng.normal(size=(300, 20))
    >>> model = PyraMap().fit(x[:250])
    >>> model.embedding_.shape
    (250, 2)
    >>> model.transform(x[250:]).shape  # new rows; the map itself stays put
    (50, 2)
    """

    embedding_: np.ndarray

    def __init__(
        self,
        preset: str = "fast-s",
        *,
        n_neighbors: int = 15,
        random_state: int = 0,
    ) -> None:
        if preset not in _PRESETS:
            raise ValueError(f"preset must be one of {list(_PRESETS)}, got {preset!r}")
        if n_neighbors < 2:
            raise ValueError("n_neighbors must be at least 2")
        self.preset = preset
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, x: Any) -> PyraMap:
        """Draw the map of ``x``, a matrix with one row per point."""
        x = _table(x)
        n = len(x)
        if n < 5:
            raise ValueError(f"PyraMap needs at least 5 rows, got {n}")
        if x.shape[1] < 2:
            raise ValueError("PyraMap needs at least 2 columns: 1 is a line already")
        if (x == x[0]).all():
            raise ValueError("Every row is the same: there is nothing to map")
        preset, seed = _PRESETS[self.preset], int(self.random_state)
        k = min(self.n_neighbors, max(2, (n - 1) // 3))
        self._mean, self._axes = _principal_axes(x, seed=seed)
        z = np.ascontiguousarray((x - self._mean) @ self._axes.T)
        if preset.perplexity is None:
            idx, dist = nearest(z, k, probes=preset.probes, seed=seed)
        else:
            perplexity = min(preset.perplexity, (n - 1) / 3)
            wide = max(k, int(3 * perplexity))
            idx, dist = nearest(z, wide, probes=preset.probes, seed=seed)
        radius = dist[:, :k].astype(np.float64).mean(1)
        scale = density_scale(radius, typical_radius(radius))
        weights = fine_weights = neighbour_weights(idx[:, :k], scale)
        if preset.perplexity is not None:
            fine_weights = perplexity_weights(idx, dist, perplexity, scale)
        idx, dist = idx[:, :k], dist[:, :k]
        self.embedding_ = draw(
            pyramid(idx, z, seed=seed),
            weights,
            fine_weights,
            idx,
            dist,
            coarse_grids=preset.coarse_grids,
            seed=seed,
        )
        self._frozen = FrozenMap(z, self.embedding_, radius, k)
        return self

    def fit_transform(self, x: Any) -> np.ndarray:
        """Draw the map of ``x`` and return it: the same as ``fit(x).embedding_``."""
        return self.fit(x).embedding_

    def transform(self, x: Any) -> np.ndarray:
        """Place new rows on the fitted map, without moving any point on it.

        Every row is placed by itself: alone, in another order or among other new
        rows, it lands on the same spot. Fitted rows passed in again land near,
        not exactly on, their own points.
        """
        if not hasattr(self, "_frozen"):
            raise ValueError("Call fit before transform")
        if len(self.embedding_) < 20:
            raise ValueError("Placing new rows needs a map fitted on at least 20 rows")
        x = _table(x)
        if x.shape[1] != len(self._mean):
            raise ValueError(
                f"The map was fitted on {len(self._mean)} columns, got {x.shape[1]}"
            )
        # One product per row, so that its rounding cannot depend on the others.
        z = np.matmul(self._axes, (x - self._mean)[:, :, None])[:, :, 0]
        return self._frozen.place(z)


def _table(x: Any) -> np.ndarray:
    """``x`` as a finite float32 matrix."""
    with np.errstate(over="ignore"):
        x = np.ascontiguousarray(x, dtype=F32)
    if x.ndim != 2:
        raise ValueError(f"Expected a matrix, one row per point, got {x.ndim}-D data")
    size = np.abs(x)
    if np.isnan(size).any():
        raise ValueError("The data has missing values. Fill or drop them first")
    if (size > 1e18).any():
        raise ValueError("Values must be finite and below 1e18 in size: rescale them")
    return x


def _principal_axes(x: np.ndarray, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The mean and up to 50 leading principal axes, by random projection.

    Halko, Martinsson and Tropp (2011), with two power iterations.
    """
    rng = np.random.default_rng(seed)
    keep = min(50, x.shape[1])
    mean = x.mean(0, dtype=np.float64).astype(F32)
    centred = x - mean
    q = centred @ rng.standard_normal((x.shape[1], keep + 10)).astype(F32)
    for _ in range(2):
        q = centred @ (centred.T @ np.linalg.qr(q)[0])
    q = np.linalg.qr(q)[0]
    axes = np.linalg.svd(q.T @ centred, full_matrices=False)[2]
    return mean, np.ascontiguousarray(axes[:keep], dtype=F32)
