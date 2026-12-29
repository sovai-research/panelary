"""Verify window rewrites across both Polars serialisation formats."""

import json

import polars as pl
import pytest

from panelary.leakage import _compile
from panelary.leakage._types import Classification, Context


def _window():
    return {
        "function": {"Column": "x"},
        "partition_by": [{"Column": "e"}],
        "order_by": None,
        "options": {"Over": "GroupsToRows"},
    }


def test_unordered_legacy_window_is_repaired_in_the_original_format():
    findings = []
    out = _compile._walk(
        {"Window": _window()}, _compile._rule_table(), Context(time="t"), (), findings
    )
    assert out["Window"]["order_by"][0] == {"Column": "t"}
    assert out["Window"]["options"] == {"Over": "GroupsToRows"}
    assert [f.classification for f in findings] == [Classification.REWRITE]


@pytest.mark.parametrize(
    "change",
    [
        {"options": {"Rolling": {}}},
        {"options": {"Over": "unknown"}},
        {"partition_by": []},
        {"partition_by": ["bad"]},
        {"order_by": [{"Column": "t"}, {"descending": True}]},
        {"order_by": [{"Unrecognised": {}}, {"descending": False}]},
        {"function": {"Unrecognised": {}}},
        {"unknown": {}},
    ],
)
def test_unrecognised_windows_and_children_remain_refused(change):
    findings = []
    _compile._walk(
        {"Window": {**_window(), **change}},
        _compile._rule_table(),
        Context(time="t"),
        (),
        findings,
    )
    assert any(f.classification is Classification.REFUSE for f in findings)


def test_ordered_lag_round_trips_and_uses_only_earlier_values():
    source = pl.col("x").shift(1).over("e", order_by="t")
    compiled = _compile.causalize(source, time="t", entity="e")
    assert json.loads(compiled.meta.serialize(format="json")) == json.loads(
        source.meta.serialize(format="json")
    )
    frame = pl.DataFrame(
        {"e": ["a", "b", "b", "a"], "t": [2, 1, 2, 1], "x": [30, 50, 60, 20]}
    )
    assert frame.select(compiled).to_series().to_list() == [20, None, 50, None]
