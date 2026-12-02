"""The scikit-learn export predicts the margins and probabilities of the ensemble."""

import pickle

import numpy as np
import pytest
from catboost import CatBoostClassifier, CatBoostRegressor

import boxwood as bw

pytest.importorskip("sklearn")


def data(task, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    s = X[:, 0] * 2 + X[:, 1] ** 2 - X[:, 2] + rng.normal(scale=0.3, size=n)
    y = {"regression": s, "binary": (s > 1).astype(int), "multiclass": np.digitize(s, [0, 1, 3])}[task]
    return X, y


def model(task, depth=5, **params):
    X, y = data(task)
    if task == "regression":
        return CatBoostRegressor(iterations=40, depth=depth, verbose=0, random_seed=0, thread_count=1, **params).fit(X, y)
    loss = "MultiClass" if task == "multiclass" else "Logloss"
    return CatBoostClassifier(iterations=40, depth=depth, loss_function=loss, verbose=0, random_seed=0, thread_count=1,
                              **params).fit(X, y)


def raw(gb, X):
    """The raw prediction: predict of a regressor, decision_function of a classifier."""
    from sklearn.base import is_regressor

    return (gb.predict(X) if is_regressor(gb) else gb.decision_function(X)).reshape(len(X), -1)


def assert_same_predictions(ens, X):
    gb = ens.to_sklearn(X)
    np.testing.assert_allclose(raw(gb, X), ens.predict_margin(X), rtol=1e-12, atol=1e-12)
    if ens.info()["task"] != "regression":
        proba = gb.predict_proba(X)
        want = ens.predict(X)
        if ens.info()["task"] == "binary":
            want = np.column_stack([1 - want[:, 0], want[:, 0]])
        np.testing.assert_allclose(proba, want, rtol=1e-12, atol=1e-12)
    return gb


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_same_margins(task):
    X, _ = data(task, n=500, seed=1)
    assert_same_predictions(bw.ObliviousTreeEnsemble.from_catboost(model(task)), X)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_int8_refitted_and_pruned(task):
    X, y = data(task, seed=2)
    ens = bw.ObliviousTreeEnsemble.from_catboost(model(task), leaf_type="int8")
    assert_same_predictions(ens, X[:500])
    ens.fit(X[:2000], y[:2000], X[2000:], y[2000:], strategy="fixed", lam=1.0)
    assert_same_predictions(ens, X[:500])
    pruned = bw.ObliviousTreeEnsemble.from_catboost(model(task)).prune(X[:2000], y[:2000], split_budget=60,
                                                                        strategy="fixed", lam=1.0)
    assert pruned.info()["n_splits"] <= 60
    assert_same_predictions(pruned, X[:500])


def test_node_counts_and_pickle():
    X, _ = data("regression", n=800, seed=3)
    ens = bw.ObliviousTreeEnsemble.from_catboost(model("regression", depth=3))
    gb = ens.to_sklearn(X)
    tree = gb.estimators_[0, 0].tree_
    assert tree.n_node_samples[0] == len(X) + 2 ** 3  # each leaf adds one, so no count is 0
    assert ens.to_sklearn().estimators_[0, 0].tree_.n_node_samples[0] == 2 ** 3  # without X: one per leaf
    back = pickle.loads(pickle.dumps(gb))
    np.testing.assert_array_equal(back.predict(X), gb.predict(X))


def test_missing_values_go_the_way_of_boxwood():
    """The exported trees route NaN as boxwood does (scikit-learn's gradient boosting itself rejects NaN)."""
    X, y = data("regression", seed=4)
    X[::5, 1] = np.nan
    for nan_mode in ("Min", "Max"):
        ens = bw.ObliviousTreeEnsemble.from_catboost(model("regression", depth=4, nan_mode=nan_mode).fit(X, y))
        gb = ens.to_sklearn()
        trees = np.zeros(len(X))
        for est in gb.estimators_[:, 0]:
            trees += est.predict(X)
        np.testing.assert_allclose(trees, ens.predict_margin(X)[:, 0], rtol=1e-12, atol=1e-12)


def test_categorical_models_are_refused():
    import pandas as pd

    X, y = data("regression")
    frame = pd.DataFrame(X, columns=[f"x{j}" for j in range(6)])
    frame["c"] = np.where(y > 1, "a", "b")
    cb = CatBoostRegressor(iterations=5, depth=3, verbose=0, cat_features=["c"]).fit(frame, y)
    with pytest.raises(ValueError, match="numeric"):
        bw.ObliviousTreeEnsemble.from_catboost(cb).to_sklearn()
