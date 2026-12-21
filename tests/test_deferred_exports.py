"""Cold imports must preserve Polars extensions and the public API."""

import subprocess
import sys


def test_rolling_namespace_does_not_need_estimators_until_first_use() -> None:
    # The rest of the suite may already have used the estimators.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import sys
import polars as pl
import panelary as pn

features = pn.registry.to_records()
expr = pl.col("v").ts
assert hasattr(expr, "rolling_xi")
assert "panelary.depend" not in sys.modules
assert "panelary.clean" not in sys.modules
assert "panelary.validation" not in sys.modules
result = pl.DataFrame({"v": range(30)}).select(expr.rolling_xi(window=10))
assert result.height == 30
assert result.to_series().drop_nulls().len() > 0
for name in ("clean", "depend", "validation", "detect"):
    assert name in pn.__all__ and name in dir(pn)
    assert getattr(pn, name) is importlib.import_module("panelary." + name)
assert pn.registry.to_records() == features
""",
        ],
        check=True,
    )


def test_cold_import_registers_accessors_before_loading_numerical_code() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import polars as pl

before = set(sys.modules)
import panelary as pn

expr = pl.col("v")
assert all(hasattr(expr, name) for name in ("panel", "xs", "ts", "catch22"))
assert "numpy" not in set(sys.modules) - before
assert "panelary.econ" not in sys.modules
assert "panelary.feature_extractors._stats" not in sys.modules

from panelary.registry import registry
assert registry is pn.registry
assert {"econ", "factor", "label", "sample"} <= set(registry.namespaces())
assert pl.DataFrame({"v": [3, 4]}).select(expr.ts.absolute_energy()).item() == 25
from panelary.select import mrmr
assert callable(pn.select) and pn.select.mrmr is mrmr
""",
        ],
        check=True,
    )
