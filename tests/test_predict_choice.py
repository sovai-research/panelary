"""Release-aware supervised model selection against direct earlier fits."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nogpu import ng
from nogpu._predict_choice import choose_predict
from nogpu.pyra import PyraBoost

pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("catboost")

_BOOST = {
    "target": "y",
    "iterations": 1,
    "depth": 1,
    "offset": "none",
    "stabilize": "none",
    "smoothing": "none",
    "locality": "none",
    "confidence": "none",
    "seed": 42,
}


def _line(n):
    x = np.arange(n, dtype=float)
    return pl.DataFrame({"x": x, "y": 2.5 * x + 0.3})


def test_table_matches_manual_expanding_fits_and_never_uses_unlabelled_rows():
    data = _line(96)
    query = pl.DataFrame({"x": [80.0, 1e5], "y": [None, np.nan]})
    options = dict(_BOOST, model_task="regression")
    report, out = choose_predict(
        pl.concat([query.head(1), data, query.tail(1)]), options=options, run=True
    )
    assert out["entity"].to_list() == [0, 97]
    assert report["selected"] == "ridge"
    assert report["work"] == {
        "fits": 3,
        "controls": 7,
        "matched": 24,
        "blocks": 3,
        "rows": 336,
    }
    errors = []
    for end in (72, 80, 88):
        past = data.head(end)
        block = data.slice(end, 8)
        native = ng.predict_a(past, new_data=block, **options)["prediction"].to_numpy()
        # For this exact line, standardized ridge shrinks slope by n / (n+1).
        level = past["y"].mean()
        slope = 2.5 * end / (end + 1)
        ridge = level + slope * (block["x"].to_numpy() - past["x"].mean())
        errors.append(
            [
                np.mean(abs(pred - block["y"].to_numpy()))
                for pred in (native, ridge, level)
            ]
        )
    for name, mae in zip(
        ("predict_a", "ridge", "mean"), np.mean(errors, axis=0), strict=True
    ):
        assert report["scores"][name] == pytest.approx(mae)
    explicit = dict(options, new_data=query.with_columns(y=pl.lit(1e8)))
    other, requested = choose_predict(data, options=explicit, run=True)
    assert report == other
    np.testing.assert_array_equal(out["prediction"], requested["prediction"])
    explicit["new_data"] = {"x": [-1e9]}
    assert choose_predict(data, options=explicit, run=False) == (report, None)


def test_dated_folds_keep_whole_dates_and_respect_both_clocks(monkeypatch):
    x = np.arange(102)
    clock = x // 2
    release = clock + 2
    release[1] = 38  # A very late label, unavailable in the first fold.
    panel = pl.DataFrame(
        {
            "id": np.where(x % 2, "private-a", "private-b"),
            "time": clock,
            "known_at": release,
            "available_at": clock,
            "x": x,
            "y": 1.5 * x + 0.25,
        }
    ).reverse()
    options = dict(_BOOST, as_of=48)
    seen = []
    fit = PyraBoost.fit

    def trace(model, data, **kwargs):
        seen.append((kwargs["as_of"], data))
        return fit(model, data, **kwargs)

    predict = PyraBoost.predict

    def trace_query(model, data):
        assert data["time"].n_unique() == 1
        assert "y" not in data and "known_at" not in data
        return predict(model, data)

    monkeypatch.setattr(PyraBoost, "fit", trace)
    monkeypatch.setattr(PyraBoost, "predict", trace_query)
    report, out = choose_predict(panel, options=options, run=True)
    assert "private-" not in json.dumps(report, allow_nan=False)
    assert report["work"]["matched"] == 24
    assert report["work"]["fits"] == len(seen)
    assert out.columns == ["id", "time", "prediction"]
    assert_frame_equal(
        out.drop("prediction"), panel.filter(pl.col("time") == 48).select("id", "time")
    )
    assert [cutoff for cutoff, _ in seen[:3]] == [35, 39, 43]
    for cutoff, past in seen:
        expected = panel.filter(pl.col("time") < cutoff, pl.col("known_at") <= cutoff)
        assert_frame_equal(past, expected)
    # This later publication must not replace the timely row even though it
    # was known by the final cutoff.
    revised = panel.filter(pl.col("x") == 10).with_columns(
        available_at=pl.lit(6, dtype=pl.Int64),
        x=pl.lit(10**8, dtype=pl.Int64),
        y=pl.lit(-1e9),
    )
    changed = pl.concat([revised, panel]).with_columns(
        y=pl.when(pl.col("known_at") > 48).then(-1e8).otherwise(pl.col("y")),
        x=pl.when(pl.col("time") > 48).then(-(10**8)).otherwise(pl.col("x")),
    )
    decision, poisoned = choose_predict(changed, options=options, run=True)
    assert decision == report
    assert_frame_equal(poisoned, out, check_exact=True)

    raw = panel.to_dicts()
    for row in raw:
        if row["known_at"] > 48:
            row["y"] = "unreleased"
    decision, hidden = choose_predict(raw, options=options, run=True)
    assert decision == report
    assert_frame_equal(hidden, out, check_exact=True)


def test_classification_uses_training_classes_and_returns_the_original_labels():
    x = np.random.default_rng(1).normal(size=(120, 2))
    labels = np.where(x[:, 0] + 2 * x[:, 1] > 0.3, "up", "down")
    table = pl.DataFrame({"x": x[:, 0], "z": x[:, 1], "y": labels})
    query = {"x": [0.0, 0.2], "z": [1.0, -1.0], "y": ["unseen", "unseen"]}
    options = dict(_BOOST, new_data=query)
    report, result = choose_predict(table, options=options, run=True)
    assert report["metric"] == "error_rate"
    assert report["selected"] == "ridge"
    assert set(report["scores"]) == {"predict_a", "ridge", "majority"}
    assert report["wins"]["ridge"] >= 2
    assert result["prediction"].to_list() == ["up", "down"]
    assert "unseen" not in json.dumps(report, allow_nan=False)


def test_auto_task_drift_reverts_to_a_without_learning_fold_type_from_holdout():
    x = np.arange(80)
    y = (x % 2).astype(float)
    y[-8:] = np.arange(8) * 0.125
    data = pl.DataFrame({"x": x, "y": y})
    kwargs = dict(_BOOST, new_data={"x": [80]})
    decision, result = choose_predict(data, options=kwargs, run=True)
    assert decision["selected"] == "predict_a"
    assert "changed at the final fit" in decision["reason"]
    assert_frame_equal(result, ng.predict_a(data, **kwargs), check_exact=True)


def test_missing_values_are_imputed_on_training_only():
    data = _line(90).with_columns(
        x=pl.when(pl.col("x") % 11 == 0).then(None).otherwise(pl.col("x"))
    )
    opts = dict(_BOOST, new_data={"x": [None, 300.0]})
    report, result = choose_predict(data, options=opts, run=True)
    assert report["selected"] == "ridge"
    assert result.item(0, "prediction") == pytest.approx(data["y"].mean())
    assert result["prediction"].is_finite().all()


@pytest.mark.parametrize("reason", ["numeric", "earlier blocks"])
def test_unsupported_comparison_matches_generation_a(reason):
    data = _line(12 if reason == "earlier blocks" else 60)
    if reason == "numeric":
        data = data.with_columns(category=pl.lit("group"))
    opts = dict(_BOOST, new_data=data.tail(2))
    report, result = choose_predict(data, options=opts, run=True)
    assert report["selected"] == "predict_a"
    assert reason in report["reason"]
    assert report["work"]["fits"] == 1
    assert not report["scores"]
    assert_frame_equal(result, ng.predict_a(data, **opts), check_exact=True)


def test_unreleased_labels_and_invalid_requests_never_get_a_prediction():
    panel = _line(50).with_columns(time=pl.int_range(pl.len()))
    with pytest.raises(ValueError, match="known_at"):
        choose_predict(panel, options=dict(_BOOST, as_of=48), run=True)
    with pytest.raises(ValueError, match="target cannot be a feature"):
        choose_predict(_line(50), options=dict(_BOOST, columns=["x", "y"]), run=False)
    with pytest.raises(ValueError, match="Pass only one"):
        choose_predict(
            _line(50),
            options=dict(
                _BOOST, task="auto", model_task="regression", new_data={"x": [5]}
            ),
            run=False,
        )


def test_majority_can_win_after_a_change_in_the_relation():
    x = np.random.default_rng(1).normal(size=80)
    y = np.where(x > np.median(x), "up", "down")
    y[-24:] = np.where(x[-24:] > 0, "down", "up")
    opts = {
        "target": "y",
        "iterations": 3,
        "depth": 3,
        "seed": 42,
        "new_data": {"x": [-9.0, 9.0]},
    }
    decision, predictions = choose_predict({"x": x, "y": y}, options=opts, run=True)
    assert decision["selected"] == "majority"
    assert decision["wins"]["majority"] >= 2
    mode = "up" if (y == "up").sum() > (y == "down").sum() else "down"
    assert predictions["prediction"].to_list() == [mode, mode]


def test_nanoscale_event_and_label_releases_match_integer_steps():
    t = np.arange(60)
    data = _line(60).with_columns(time=t, known_at=t + 2)
    cut = 58
    expected, by_step = choose_predict(data, options=dict(_BOOST, as_of=cut), run=True)
    instant = np.datetime64("2025-03-01T10:00:00", "ns")
    times = instant + t.astype("timedelta64[ns]")
    dated = data.with_columns(time=times, known_at=times + np.timedelta64(2, "ns"))
    report, by_date = choose_predict(
        dated, options=dict(_BOOST, as_of=str(times[cut])), run=True
    )
    assert report == expected
    assert report["work"]["blocks"] == 3
    assert by_date["time"].equals(dated["time"].slice(cut, 1))
    np.testing.assert_array_equal(by_date["prediction"], by_step["prediction"])
