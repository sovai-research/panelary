"""``pn.impute`` and ``pn.select`` reach the Pyra models by name."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import panelary as pn

pytest.importorskip("scipy")


@pytest.fixture
def panel() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    base = rng.normal(size=600).cumsum() / 10
    frame = pl.DataFrame(
        {
            "sensor": ["a"] * 300 + ["b"] * 300,
            "hour": list(range(300)) * 2,
            "left": base + 0.1 * rng.normal(size=600),
            "right": base + 0.1 * rng.normal(size=600),
        }
    )
    return frame.with_columns(
        left=pl.when(pl.col("hour") % 50 > 5).then("left"),
        up=pl.col("right").abs() > 1,
    )


def test_impute(panel: pl.DataFrame) -> None:
    out = pn.impute(panel, method="pyra", columns=["left", "right"], warmup=100)
    assert_frame_equal(
        out,
        pn.pyra.impute(
            panel, columns=["left", "right"], warmup=100, entity="sensor", time="hour"
        ),
    )
    assert out.filter(pl.col("hour") >= 100)["left"].null_count() == 0
    assert out.filter(pl.col("hour") < 100)["left"].null_count() > 0


def test_impute_keeps_the_container(panel: pl.DataFrame) -> None:
    kwargs = {"method": "pyra", "columns": ["left", "right"], "warmup": 100}
    assert isinstance(pn.impute(panel.lazy(), **kwargs), pl.LazyFrame)
    assert isinstance(
        pn.impute(pn.PanelFrame(panel, "sensor", "hour"), **kwargs), pn.PanelFrame
    )


def test_select(panel: pl.DataFrame) -> None:
    full = panel.drop_nulls()
    chosen = pn.select(full, method="pyra", target="up", k=1)
    assert chosen == pn.pyra.select(full, target="up", k=1)
    assert pn.select(full, method="pyra", target="up", k=1, columns="left") == ["left"]


def test_select_needs_a_target(panel: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="'pyra' is supervised"):
        pn.select(panel, method="pyra")


def test_unknown_methods_name_pyra(panel: pl.DataFrame) -> None:
    for verb in (pn.impute, pn.select):
        with pytest.raises(ValueError, match="'pyra'"):
            verb(panel, method="nope")
