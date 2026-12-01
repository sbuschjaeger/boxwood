"""The committed example models predict exactly the committed reference margins.

examples/models/<task>/expected.csv holds the margins boxwood computed for test.csv on x86-64 with
the scalar backend. CI runs these tests on every system and compiler of its matrix, so they check
that every platform, compiler, backend and thread count predicts the same bits, and that the
examples' models stay valid.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoost

import boxwood as bw

MODELS = Path(__file__).resolve().parent.parent / "examples" / "models"
TASKS = ("regression", "binary", "multiclass")


def load(task):
    """The model, the test features and the reference margins of `task`. float_precision="round_trip"
    makes pandas parse every number exactly; its default parser can be off in the last bit."""
    text = (MODELS / task / "model.json").read_text(encoding="utf-8")
    test = pd.read_csv(MODELS / task / "test.csv", dtype={"color": str, "city": str}, float_precision="round_trip")
    expected = pd.read_csv(MODELS / task / "expected.csv", float_precision="round_trip").to_numpy()
    return text, test.drop(columns="y"), expected


@pytest.mark.parametrize("task", TASKS)
def test_every_backend_and_thread_count_predicts_the_reference(task):
    text, X, expected = load(task)
    ens = bw.ObliviousTreeEnsemble.from_catboost_json(text)
    for backend in bw.backends():
        ens.set_backend(backend)
        for threads in (1, 4):
            ens.set_threads(threads)
            np.testing.assert_array_equal(ens.predict_margin(X), expected, err_msg=f"{backend}, {threads} threads")


@pytest.mark.parametrize("task", TASKS)
def test_import_from_a_catboost_object_save_and_pickle_keep_the_bits(task):
    text, X, expected = load(task)
    cb = CatBoost().load_model(str(MODELS / task / "model.json"), format="json")
    ens = bw.ObliviousTreeEnsemble.from_catboost(cb)
    np.testing.assert_array_equal(ens.predict_margin(X), expected)
    np.testing.assert_array_equal(bw.ObliviousTreeEnsemble.from_bytes(ens.to_bytes()).predict_margin(X), expected)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ens)).predict_margin(X), expected)


@pytest.mark.parametrize("task", TASKS)
def test_agrees_with_catboost_and_int8_stays_close(task):
    text, X, expected = load(task)
    cb = CatBoost().load_model(str(MODELS / task / "model.json"), format="json")
    cb_margin = np.asarray(cb.predict(X, prediction_type="RawFormulaVal")).reshape(expected.shape)
    assert np.max(np.abs(expected - cb_margin) / np.maximum(1.0, np.abs(cb_margin))) <= 1e-5
    q8 = bw.ObliviousTreeEnsemble.from_catboost_json(text, leaf_type="int8")
    assert np.max(np.abs(q8.predict_margin(X) - expected)) < 0.05
