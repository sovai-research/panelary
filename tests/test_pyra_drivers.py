"""Two-day forecasts use only released training rows and aligned numeric readings."""

import pickle

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
cb = pytest.importorskip("catboost")

from nogpu.pyra import PyraBoost

FEATURES = ["sales", "yesterday", "weekly", "average", "before", "now"]
OPTIONS = {
    "features": FEATURES,
    "entity": "store",
    "time": "day",
    "target": "target",
    "known_at": "known",
    "as_of": 88,
    "available_at": "ready",
}
PAIRS = {"before": "now"}


def panel():
    rng = np.random.default_rng(38)
    frames = []
    for g in [2, 12, 21]:
        x = rng.integers(0, 4, 108).astype(float)
        y = rng.normal(50 + g, 3, 108) + 2 * x + np.arange(108) % 7
        t = np.arange(6, 106)
        frames.append(
            pd.DataFrame(
                {
                    "store": g,
                    "day": t,
                    "target": y[t + 2],
                    "known": t + 2,
                    "ready": t,
                    "sales": y[t],
                    "yesterday": y[t - 1],
                    "weekly": y[t - 5],
                    "average": np.lib.stride_tricks.sliding_window_view(y, 7).mean(1)[
                        :-2
                    ],
                    "before": x[t - 2],
                    "now": x[t],
                }
            )
        )
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["day", "store"])
        .reset_index(drop=True)
    )


def fit(a, mode="drivers", **kw):
    return PyraBoost(stabilize=mode).fit(a, **OPTIONS, **kw)


def test_default_preserved_and_explicit_catboost_matches():
    a = panel()
    rows = a[a.known <= 88]
    q = a[a.day >= 88]
    automatic = fit(a, "auto")
    assert automatic.info_["effective_stabilize"] == "recent"
    m = fit(a)
    assert m.info_["iterations"] == 60
    assert m.info_["driver_pairs"] == [["before", "now"]]
    fields = m.predict_components(q)
    fixed = fit(
        a, driver_pairs=PAIRS, lag_features={0: "sales", 1: "yesterday", 5: "weekly"}
    )
    np.testing.assert_array_equal(fixed.predict(q), m.predict(q))
    z = fit(a, "drivers_only")
    assert z.info_["iterations"] == 0 and z.model_ is None
    np.testing.assert_array_equal(fields["driver_forecast"], z.predict(q))

    def design(f):
        return f[["store", *FEATURES]].assign(
            store=f.store.map({12: "0", 2: "1", 21: "2"})
        )

    plain = cb.CatBoostRegressor(
        iterations=60,
        depth=4,
        learning_rate=0.08,
        cat_features=[0],
        allow_writing_files=False,
        random_seed=0,
        thread_count=1,
        verbose=False,
    )
    trees = plain.fit(design(rows), rows.target).predict(design(q), thread_count=1)
    np.testing.assert_array_equal(trees, fields["trees"])
    np.testing.assert_allclose(m.predict(q), 0.55 * z.predict(q) + 0.45 * trees)
    terms = sum(
        fields[k] for k in ("center", "lag_effect", "weekday_effect", "driver_effect")
    )
    np.testing.assert_allclose(terms.clip(0), fields["driver_forecast"])
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(m)).predict(q.iloc[:1]), m.predict(q)[:1]
    )


@pytest.mark.parametrize("mode", ["drivers", "drivers_only"])
def test_future_changes_do_not_affect_fit(mode):
    a = panel()
    q = a[a.day == 88]
    train = a[a.known <= 88]
    m = fit(train, mode)
    a.loc[a.known > 88, ["target", *FEATURES]] = 1e12
    other = fit(a, mode)
    np.testing.assert_array_equal(m.predict(q), other.predict(q))
    np.testing.assert_array_equal(m.predict(q), m.predict(q.iloc[::-1])[::-1])
    with pytest.raises(ValueError):
        m.predict(q.assign(ready=89))
    with pytest.raises(ValueError):
        m.predict(train.tail(1))
    with pytest.raises(ValueError):
        fit(train.assign(ready=train.day + 1), mode)


def test_tiny_changes_survive_translation():
    a = panel()
    a[["before", "now"]] *= 2.0**-30
    b = a.copy()
    b[["before", "now"]] += 0.75
    first = fit(a, "drivers_only").predict(a[a.day == 88])
    second = fit(b, "drivers_only").predict(b[b.day == 88])
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-11)


def test_unverified_inputs_and_unseen_stores():
    a = panel()
    with pytest.raises(ValueError, match="driver mode"):
        fit(a, "auto", driver_pairs=PAIRS)
    with pytest.raises(ValueError, match="separation"):
        fit(a, driver_pairs={"now": "before"})
    with pytest.raises(ValueError, match="seven-step mean"):
        fit(a.assign(average=a.average + 1))
    with pytest.raises(ValueError, match="unambiguous"):
        fit(a.assign(before=0, now=0))
    with pytest.raises(ValueError, match="distinct"):
        fit(a, driver_pairs={"before": "before"})
    with pytest.raises(ValueError, match="no tree"):
        PyraBoost(stabilize="drivers_only", depth=5).fit(a, **OPTIONS)
    m = fit(a)
    q = a[a.day == 88].copy()
    q.iloc[0, q.columns.get_loc("store")] = 41
    q.iloc[1, q.columns.get_loc("now")] = np.nan
    parts = m.predict_components(q)
    np.testing.assert_array_equal(parts["tree_weight"], [1, 1, 0.45])
    np.testing.assert_array_equal(m.predict(q)[:2], parts["trees"][:2])
    with pytest.raises(ValueError, match="known entities"):
        fit(a, "drivers_only").predict(q)


@pytest.mark.parametrize("policy", ["fixed", "adaptive"])
def test_predict_and_plan_replay_with_future_changes(policy):
    import json

    import polars as pl

    from nogpu import ng

    a = panel()
    f = pl.from_pandas(a)
    opts = {
        "target": "target",
        "columns": FEATURES,
        "entity": "store",
        "time": "day",
        "as_of": 88,
        "known_at": "known",
        "available_at": "ready",
        "model_task": "regression",
        "stabilize": "drivers",
        "driver_pairs": PAIRS,
        "policy": policy,
    }
    direct = ng.predict(f, **opts)
    result, decision = ng.run(f, task="predict", **opts)
    assert result.equals(direct)
    if policy == "fixed":
        np.testing.assert_allclose(result["prediction"], fit(a).predict(a[a.day == 88]))
    a.loc[a.known > 88, "target"] = -1e15
    a.loc[a.day > 88, FEATURES] = 1e15
    fresh = pl.from_pandas(a)
    assert ng.execute(json.loads(json.dumps(decision)), fresh).equals(direct)
    assert ng.predict(fresh, **opts).equals(direct)
    with pytest.raises(ValueError):
        ng.predict(f, **(opts | {"driver_pairs": {"now": "before"}}))
