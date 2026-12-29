"""What every Pyra model promises, checked for each of them in the same way."""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import re
import subprocess
import sys

import pytest

import panelary.pyra as pyra

_ROOT = pathlib.Path(pyra.__file__).parent
_HOME = {
    "PyraBoost": "_boost",
    "PyraChange": "_change",
    "PyraCluster": "_cluster",
    "PyraDetect": "_detect",
    "PyraForecast": "_forecast",
    "PyraImpute": "_impute",
    "PyraMap": "_map",
    "PyraMonitor": "_detect",
    "PyraSelect": "_select",
}
_FUNCTIONS = [n for n in pyra.__all__ if n.islower()]


def _home(name: str) -> str:
    return _HOME.get(name) or _HOME["Pyra" + name.capitalize()]


def _load(name: str):
    pytest.importorskip("scipy")
    if name == "PyraBoost":
        pytest.importorskip("catboost")
    return getattr(pyra, name)


def test_every_model_is_listed() -> None:
    assert sorted(_HOME) == [n for n in pyra.__all__ if n.startswith("Pyra")]
    assert {_home(n) for n in pyra.__all__} == set(_HOME.values())


@pytest.mark.parametrize("name", pyra.__all__)
def test_says_what_it_does_and_shows_it(name: str) -> None:
    doc = inspect.getdoc(_load(name)) or ""
    assert "Examples" in doc and ">>>" in doc, f"{name} needs a runnable example"


@pytest.mark.parametrize("name", _FUNCTIONS)
def test_panel_functions_share_one_shape(name: str) -> None:
    params = inspect.signature(_load(name)).parameters
    names = list(params)
    assert names[0] == "data"
    assert {"entity", "time"} <= set(names)
    assert all(
        p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
        for p in list(params.values())[1:]
    ), "everything after the panel is passed by name"


@pytest.mark.parametrize("module", sorted(set(_HOME.values())))
def test_import_stays_light(module: str) -> None:
    code = (
        f"import sys; import panelary.pyra.{module}; "
        "heavy = {'scipy', 'sklearn', 'pandas', 'catboost', 'numba'} & "
        "{m.split('.')[0] for m in sys.modules}; assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_sources_name_no_path_on_someones_machine() -> None:
    found = [
        str(path.relative_to(_ROOT))
        for path in sorted(_ROOT.rglob("*.py"))
        if re.search(r"/(Users|home)/\w", path.read_text(encoding="utf-8"))
    ]
    assert not found
