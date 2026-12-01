"""The committed example models predict exactly the committed reference margins.

examples/models/<task>/expected.csv holds the margins boxwood computed for test.csv on x86-64 with
the scalar backend. CI runs these tests on every system and compiler of its matrix, so they check
that every platform, compiler, backend and thread count predicts the same bits, and that the
examples' models stay valid. A build with BOXWOOD_FMA=ON (bw.bit_exact() is false) only has to be
within 1e-6.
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


def assert_same(got, want, err_msg=""):
    """Bit for bit, or within 1e-6 in a build that fuses multiply-adds."""
    if bw.bit_exact():
        np.testing.assert_array_equal(got, want, err_msg=err_msg)
    else:
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6, err_msg=err_msg)


def read_exact(path):
    """A CSV file with every number parsed by Python's float, which is exact; pandas' own parsers can be off
    in the last bit. An empty field is NaN; the categorical columns stay strings."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in frame.columns:
        if column not in ("color", "city"):
            frame[column] = [float(v) if v else float("nan") for v in frame[column]]
    return frame


def load(task):
    """The model, the test features and the reference margins of `task`."""
    text = (MODELS / task / "model.json").read_text(encoding="utf-8")
    test = read_exact(MODELS / task / "test.csv")
    expected = read_exact(MODELS / task / "expected.csv").to_numpy()
    return text, test.drop(columns="y"), expected


@pytest.mark.parametrize("task", TASKS)
def test_every_backend_and_thread_count_predicts_the_reference(task):
    text, X, expected = load(task)
    ens = bw.ObliviousTreeEnsemble.from_catboost_json(text)
    for backend in bw.backends():
        ens.set_backend(backend)
        for threads in (1, 4):
            ens.set_threads(threads)
            assert_same(ens.predict_margin(X), expected, err_msg=f"{backend}, {threads} threads")


@pytest.mark.parametrize("task", TASKS)
def test_import_from_a_catboost_object_save_and_pickle_keep_the_bits(task):
    text, X, expected = load(task)
    cb = CatBoost().load_model(str(MODELS / task / "model.json"), format="json")
    ens = bw.ObliviousTreeEnsemble.from_catboost(cb)
    margin = ens.predict_margin(X)
    assert_same(margin, expected)
    np.testing.assert_array_equal(bw.ObliviousTreeEnsemble.from_bytes(ens.to_bytes()).predict_margin(X), margin)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(ens)).predict_margin(X), margin)


@pytest.mark.parametrize("task", TASKS)
def test_agrees_with_catboost_and_int8_stays_close(task):
    text, X, expected = load(task)
    cb = CatBoost().load_model(str(MODELS / task / "model.json"), format="json")
    cb_margin = np.asarray(cb.predict(X, prediction_type="RawFormulaVal")).reshape(expected.shape)
    assert np.max(np.abs(expected - cb_margin) / np.maximum(1.0, np.abs(cb_margin))) <= 1e-5
    q8 = bw.ObliviousTreeEnsemble.from_catboost_json(text, leaf_type="int8")
    assert np.max(np.abs(q8.predict_margin(X) - expected)) < 0.05
