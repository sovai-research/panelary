"""Type aliases."""

from __future__ import annotations

from collections.abc import Callable
from typing import (
    TYPE_CHECKING,
    Literal,
    TypeAlias,
)

import polars as pl

try:  # polars>=1.0 moved type aliases to the private `_typing` module
    from polars._typing import ClosedInterval as ClosedInterval
except ImportError:  # pragma: no cover - older polars
    if not TYPE_CHECKING:
        from polars.type_aliases import ClosedInterval as ClosedInterval

# general
PolarsFrame: TypeAlias = pl.DataFrame | pl.LazyFrame

# cross validation
EagerSplitter: TypeAlias = Callable[
    [pl.DataFrame | pl.LazyFrame], tuple[pl.DataFrame, pl.DataFrame]
]
LazySplitter: TypeAlias = Callable[
    [pl.DataFrame | pl.LazyFrame], tuple[pl.LazyFrame, pl.LazyFrame]
]


# feature extraction
DetrendMethod: TypeAlias = Literal["linear", "mean"]
