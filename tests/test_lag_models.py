"""Prove training, validation and deployment use the same release boundary."""

from __future__ import annotations

import numpy as np
import pytest

from nogpu import ng


@pytest.mark.parametrize("model", ["ridge", "prior", "tree", "distilled"])
def test_every_lag_model_ignores_unreleased_training_rows(model):
    if model in ("tree", "distilled"):
        pytest.importorskip("sklearn")
    y = np.random.default_rng(501).normal(size=196).cumsum()
    kw = {"season": 7, "origin": 168, "delay": 2, "model": model}
    fit = ng.fit_lags(y, **kw)
    mutated = ng.fit_lags(y[:166].tolist() + ["bad"] * 22, **kw)
    assert fit.setting == mutated.setting
    for t in (168, 169, 186):
        unavailable = y.copy()
        unavailable[t - 2 :] = np.nan
        assert fit.predict(y, origin=t) == mutated.predict(unavailable, origin=t)
    with pytest.raises(ValueError, match="before"):
        fit.predict(y, origin=167)
    with pytest.raises(ValueError, match="complete"):
        fit.predict(y[:165], origin=168)


def test_teacher_never_sees_labels_from_its_block(monkeypatch):
    ensemble = pytest.importorskip("sklearn.ensemble")
    base = ensemble.ExtraTreesRegressor
    trained = []

    class RecordingForest(base):
        def fit(self, x, y, **kw):
            trained.append((x.copy(), y.copy()))
            return super().fit(x, y, **kw)

    monkeypatch.setattr(ensemble, "ExtraTreesRegressor", RecordingForest)
    y = np.random.default_rng(51).normal(size=180)
    kw = {"season": 24, "origin": 168, "delay": 2, "model": "distilled"}
    ng.fit_lags(y, **kw)
    # Teachers fit immediately before blocks starting at 94,118,142.
    assert [len(labels) for _, labels in trained] == [36, 60, 84]
    for j, t in enumerate((94, 118, 142)):
        np.testing.assert_array_equal(trained[j][1], y[56 : t - 2] - y[53 : t - 5])
        z = y.copy()
        z[t - 2 :] = 8e5
        ng.fit_lags(z, **kw)
        for a, b in zip(trained[j], trained[-3 + j], strict=True):
            np.testing.assert_array_equal(a, b)


def test_lag_guards_and_constant_series():
    y = [7.0] * 192
    for season in (7, 24, 52):
        m = ng.fit_lags(y, origin=168, season=season, model="prior")
        assert m.predict(y, origin=168) == 7
    for args in (
        {"delay": 7},
        {"origin": 8},
        {"model": "other"},
        {"season": 0},
        {"delay": True},
        {"model": "prior", "season": 12},
    ):
        with pytest.raises(ValueError):
            ng.fit_lags(y, **({"origin": 168, "season": 7} | args))
    with pytest.raises(ValueError, match="finite"):
        ng.fit_lags([np.nan] + y, origin=168, season=7)
