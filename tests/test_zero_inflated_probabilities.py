"""Check probability alignment without running a model search or loading M5."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from panelary.forecasting import censored_model, zero_inflated_model
from panelary.forecasting._reduction import make_y_lag
from panelary.preprocessing import scale


class _Classifier:
    def predict_proba(self, X):
        positive = np.clip(0.25 + 0.1 * X[:, 0], 0.1, 0.9)
        return np.column_stack((1 - positive, positive))


class _Regressor:
    def __init__(self, value=4.0):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def _forecast(model, strategy, fh, regress=None, **kwargs):
    history = pl.DataFrame(
        {
            "id": ["B"] * 20 + ["A"] * 20,
            "date": [datetime(2025, 1, 1) + timedelta(days=i) for i in range(20)] * 2,
            "sales": [0.0, 1.0, 3.0, 2.0] * 5 + [4.0, 2.0, 0.0, 1.0] * 5,
        }
    )
    forecaster = model(
        freq="1d",
        lags=3,
        strategy=strategy,
        max_horizons=3,
        classify=lambda X, y: _Classifier(),
        regress=regress or (lambda X, y: _Regressor()),
        **kwargs,
    )
    return forecaster(y=history, fh=fh).sort("id", "date")


@pytest.mark.parametrize("strategy", ["recursive", "direct", "ensemble"])
@pytest.mark.parametrize("fh", [1, 3])
def test_positive_probability_follows_each_forecast(strategy, fh):
    out = _forecast(zero_inflated_model, strategy, fh)
    assert out.columns == ["id", "date", "sales", "threshold_proba"]
    assert out["id"].to_list() == ["A"] * fh + ["B"] * fh
    assert out["date"].to_list() == [datetime(2025, 1, 21 + i) for i in range(fh)] * 2
    assert out["threshold_proba"].is_between(0, 1).all()
    np.testing.assert_allclose(out["sales"], 4 * out["threshold_proba"], rtol=1e-6)


def test_inverse_transform_applies_to_sales_only():
    out = _forecast(
        zero_inflated_model, "recursive", 3, target_transform=scale(use_std=False)
    )
    means = np.repeat([1.75, 1.5], 3)
    np.testing.assert_allclose(
        out["sales"] - means, 4 * out["threshold_proba"], rtol=1e-6
    )


def test_direct_horizons_keep_their_own_fitted_regressors():
    values = iter([1.0, 3.0, 5.0])
    out = _forecast(
        zero_inflated_model, "direct", 3, regress=lambda X, y: _Regressor(next(values))
    )
    np.testing.assert_allclose(
        out["sales"] / out["threshold_proba"], [1, 3, 5, 1, 3, 5], rtol=1e-6
    )


def test_lag_history_uses_the_latest_dates_after_an_unordered_join():
    rows = pl.DataFrame(
        {
            "id": ["B", "A", "A", "B", "B", "A"],
            "time": [3, 2, 1, 1, 2, 3],
            "sales__lag_1": [30, 2, 1, 10, 20, 3],
        }
    )
    latest = make_y_lag(rows, "sales", 2).collect().sort("id")
    assert latest["time"].to_list() == [[2, 3], [2, 3]]
    assert latest["sales__lag_1"].to_list() == [[2, 3], [20, 30]]


def test_ensemble_averages_the_two_probabilities_for_each_entity_and_date():
    rec = _forecast(zero_inflated_model, "recursive", 3)
    direct = _forecast(zero_inflated_model, "direct", 3)
    ensemble = _forecast(zero_inflated_model, "ensemble", 3)
    expected = (rec["threshold_proba"] + direct["threshold_proba"]) / 2
    np.testing.assert_allclose(ensemble["threshold_proba"], expected)


def test_censored_model_preserves_its_target_only_schema():
    out = _forecast(censored_model, "recursive", 1, threshold=1.0)
    assert out.columns == ["id", "date", "sales"]
