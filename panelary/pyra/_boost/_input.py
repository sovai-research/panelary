"""Read any supported table as pandas, and code its columns for the trees."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from panelary.core.panel_frame import PanelFrame
from panelary.pyra._boost._lazy import pd


def series(s: pl.Series) -> Any:
    """One polars column as a pandas Series, without needing pyarrow.

    Categories and enums become text: an order between levels carries no
    meaning here, and a polars Categorical may number its levels differently
    from one session to the next.
    """
    kind = s.dtype
    if isinstance(kind, (pl.Categorical, pl.Enum)):
        s, kind = s.cast(pl.String), pl.String()
    if kind.is_decimal() or str(kind).endswith("Int128"):
        s, kind = s.cast(pl.Float64), pl.Float64()
    if kind == pl.Boolean and s.null_count():
        return pd.Series(s.to_list(), dtype=object, name=s.name)
    if kind == pl.Date:
        s, kind = s.cast(pl.Datetime("ms")), pl.Datetime("ms")
    if isinstance(kind, pl.Datetime):
        instants = s.to_physical().cast(pl.Datetime(kind.time_unit)).to_numpy()
        out = pd.Series(instants, name=s.name)
        if kind.time_zone is None:
            return out
        return out.dt.tz_localize("UTC").dt.tz_convert(kind.time_zone)
    if kind.is_numeric() or kind in (pl.Boolean, pl.Duration):
        return pd.Series(s.to_numpy(), name=s.name)
    if kind.is_nested() or kind == pl.Binary:
        raise ValueError(
            f"Column {s.name!r} holds {kind} values. "
            "PyraBoost reads numbers, text, booleans and dates."
        )
    if kind == pl.String:
        return pd.Series(s.to_list(), name=s.name)
    return pd.Series(s.to_list(), dtype=object, name=s.name)


def read(x: Any, columns: Sequence[Any] | None = None) -> Any:
    """``x`` as a pandas DataFrame, reduced to ``columns`` when they are named."""
    if isinstance(x, PanelFrame):
        x = x.lazy()
    if isinstance(x, pl.DataFrame):
        x = x.lazy()
    if isinstance(x, pl.LazyFrame):
        if columns is not None:
            _present(x.collect_schema().names(), columns)
            x = x.select(columns)
        frame = x.collect()
        x = pd.DataFrame({name: series(frame[name]) for name in frame.columns})
    elif not isinstance(x, pd.DataFrame):
        if callable(getattr(x, "to_pandas", None)):
            x = x.to_pandas()
        else:
            a = np.asarray(x)
            if a.ndim != 2:
                raise ValueError(
                    f"Expected a two-dimensional feature table, got {a.ndim} dimension(s)"
                )
            x = pd.DataFrame(a)
    if not x.columns.is_unique:
        raise ValueError("Column names must be unique")
    if columns is not None:
        _present(x, columns)
        x = x[list(columns)]
    return x


def table(x: Any, columns: Sequence[Any] | None = None) -> Any:
    """Like :func:`read`, for a table that must hold at least one value."""
    x = read(x, columns)
    if not x.shape[1]:
        raise ValueError("The table has no columns")
    if not len(x):
        raise ValueError("The table has no rows")
    return x


def _present(have: Any, columns: Sequence[Any]) -> None:
    missing = [name for name in columns if name not in have]
    if missing:
        raise ValueError(f"Columns not in the table: {missing}")


def encode(x: Any, cats: Sequence[Any]) -> Any:
    """Number the columns, keep numbers as float64 and write categories as text."""
    if not cats and all(t.kind in "biuf" for t in x.dtypes):
        # Preserve the column-major layout of a frame built from a dict of
        # columns. Never write through an array owned by the caller.
        a = np.array(x.to_numpy(dtype=float, na_value=np.nan), order="F", copy=True)
        a[~np.isfinite(a)] = np.nan
        return pd.DataFrame(a)
    frame = {}
    for i, col in enumerate(x):
        s = x[col]
        if col in cats:
            values = s.astype(object)
            domain = pd.api.types.infer_dtype(values, skipna=True)
            if domain.startswith("mixed") and domain != "mixed-integer-float":
                raise ValueError(
                    f"Mixed categorical types in {col}, normalize them before fitting"
                )
            if domain in ("floating", "mixed-integer-float", "integer"):
                # Adding a missing value can turn an integer category into a float.
                values = values.map(_whole)
            # The prefixes keep a missing value apart from text that looks like one.
            text = ("v:" + values.astype("string")).fillna("m:")
            frame[i] = text.to_numpy(dtype=object)
        else:
            a = pd.to_numeric(s, errors="raise").to_numpy(float, na_value=np.nan)
            frame[i] = np.where(np.isfinite(a), a, np.nan)
    return pd.DataFrame(frame)


def _whole(v: Any) -> Any:
    return str(int(v)) if pd.notna(v) and np.isfinite(v) and int(v) == v else v


def is_class_target(y: Any, labels: np.ndarray) -> bool:
    """Whether ``task="auto"`` reads the target as classes.

    Whole-number measurements are often stored as floats, so a float target
    needs fewer distinct values than an integer one to count as class codes.
    """
    if isinstance(getattr(y, "dtype", None), pd.CategoricalDtype):
        return True
    if labels.dtype.kind in "OUSb":
        return True
    if labels.dtype.kind not in "iuf":
        return False
    if labels.dtype.kind == "f" and not np.all(labels == np.floor(labels)):
        return False
    upper = 5 if labels.dtype.kind == "f" else 20
    return bool(
        2 <= len(np.unique(labels)) <= max(2, min(upper, int(len(labels) ** 0.5)))
    )


def numbers(values: Any) -> np.ndarray:
    """A pandas column or frame as float64, with every missing value as NaN."""
    out: np.ndarray = values.to_numpy(dtype=float, na_value=np.nan)
    return out
