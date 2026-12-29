"""pandas, SciPy and CatBoost, each loaded the first time it is used."""

from __future__ import annotations

from typing import Any

from panelary._internal._deps import require


class _Lazy:
    """Stands in for a module until one of its names is read."""

    def __init__(self, module: str) -> None:
        self._module = module

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        module = require(self._module, extra="pyraboost", feature="PyraBoost")
        return getattr(module, name)


pd: Any = _Lazy("pandas")
catboost: Any = _Lazy("catboost")
special: Any = _Lazy("scipy.special")
linalg: Any = _Lazy("scipy.linalg")
distance: Any = _Lazy("scipy.spatial.distance")
optimize: Any = _Lazy("scipy.optimize")
