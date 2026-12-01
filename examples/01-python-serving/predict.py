#!/usr/bin/env python3
"""Load the three example models and predict with them from Python.

For each task this script imports the CatBoost model, predicts the test observations and checks
the results:

1. the margins equal boxwood's committed reference (``expected.csv``) bit for bit, whether the model
   was imported from its JSON file or from a CatBoost object;
2. they agree with CatBoost's own margins up to float32 rounding of the leaves;
3. every backend of this CPU and any number of threads give the same bits;
4. the model saved with ``to_bytes`` and loaded with ``from_bytes`` (or pickled) predicts the same;
5. int8 leaves make the model smaller and move the margins by a bounded, small amount.

It exits with an error if a check fails, so it doubles as an end-to-end test. The docs include
the sections between the ``--8<--`` markers.

    python examples/01-python-serving/predict.py
"""

import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoost

import boxwood as bw

MODELS = Path(__file__).resolve().parents[1] / "models"
TASKS = ("regression", "binary", "multiclass")


def load_test(task: str) -> "tuple[pd.DataFrame, np.ndarray]":
    """The test features of `task` (without the target) and boxwood's reference margins.

    ``float_precision="round_trip"`` makes pandas parse every number exactly; its default parser can be
    off in the last bit, and the comparison with ``expected.csv`` is bit for bit.
    """
    test = pd.read_csv(MODELS / task / "test.csv", dtype={"color": str, "city": str}, float_precision="round_trip")
    expected = pd.read_csv(MODELS / task / "expected.csv", float_precision="round_trip").to_numpy()
    return test.drop(columns="y"), expected


def check_task(task: str) -> None:
    X, expected = load_test(task)

    # --8<-- [start:import]
    # From the JSON file CatBoost writes with save_model(path, format="json") ...
    text = (MODELS / task / "model.json").read_text(encoding="utf-8")
    ens = bw.ObliviousTreeEnsemble.from_catboost_json(text)
    # ... or from a CatBoost model in memory (trained, or loaded as here).
    cb = CatBoost().load_model(str(MODELS / task / "model.json"), format="json")
    same = bw.ObliviousTreeEnsemble.from_catboost(cb)
    # --8<-- [end:import]
    assert np.array_equal(same.predict_margin(X), expected), f"{task}: from_catboost differs"

    # --8<-- [start:predict]
    # X is a DataFrame with the model's columns: six numeric, then "color" and "city" as strings.
    margin = ens.predict_margin(X)  # float64, shape (n, n_outputs): bias + the sum of the leaves
    prediction = ens.predict(X)  # the task's link of the margin: identity, sigmoid or softmax

    cb_margin = np.asarray(cb.predict(X, prediction_type="RawFormulaVal")).reshape(margin.shape)
    cb_error = float(np.max(np.abs(margin - cb_margin) / np.maximum(1.0, np.abs(cb_margin))))
    # --8<-- [end:predict]
    assert np.array_equal(margin, expected), f"{task}: margins differ from expected.csv"
    assert cb_error <= 1e-5, f"{task}: margins differ from CatBoost by {cb_error:.2e}"
    if task != "regression":
        assert np.all((prediction >= 0) & (prediction <= 1))
    if task == "multiclass":
        assert np.allclose(prediction.sum(axis=1), 1.0)

    # --8<-- [start:backends]
    # Every backend and every thread count returns the same bits; only the speed differs.
    for name in bw.backends():
        ens.set_backend(name)
        for threads in (1, 4):
            ens.set_threads(threads)
            assert np.array_equal(ens.predict_margin(X), margin)
    ens.set_backend("")  # back to the fastest
    ens.set_threads(1)
    # --8<-- [end:backends]

    # --8<-- [start:save]
    blob = ens.to_bytes()  # the model: encoding, trees, leaves, bias
    loaded = bw.ObliviousTreeEnsemble.from_bytes(blob)
    assert np.array_equal(loaded.predict_margin(X), margin)  # floats are copied raw: bit-exact
    pickled = pickle.loads(pickle.dumps(ens))  # pickle also keeps the state of the last fit
    assert np.array_equal(pickled.predict_margin(X), margin)
    # --8<-- [end:save]

    # --8<-- [start:int8]
    q8 = bw.ObliviousTreeEnsemble.from_catboost_json(text, leaf_type="int8")
    q8_error = float(np.max(np.abs(q8.predict_margin(X) - margin)))  # at most half the summed leaf steps
    # --8<-- [end:int8]
    assert q8_error < 0.05, f"{task}: int8 moved a margin by {q8_error}"

    info = ens.info()
    print(f"{task:<10} {info['n_trees']} trees, {info['n_numeric']} numeric + {info['n_categorical']} categorical "
          f"features, {info['n_outputs']} output(s): bit-exact on {len(X)} rows, CatBoost {cb_error:.1e}, "
          f"{len(blob) // 1024} KiB (int8 {len(q8.to_bytes()) // 1024} KiB, {q8_error:.1e})")


def look_inside() -> None:
    """Print the shape of the binary model and the splits of its first tree."""
    X, _ = load_test("binary")
    ens = bw.ObliviousTreeEnsemble.from_catboost_json((MODELS / "binary" / "model.json").read_text(encoding="utf-8"))
    # --8<-- [start:inside]
    info = ens.info()
    print(info["task"], info["n_trees"], info["n_splits"], info["n_outputs"])
    print(info["numeric_flat_index"], info["categorical_flat_index"])  # which column of X is which
    print(ens.splits()[0])  # tree 0 from the root level down: (source, index, kind, arg) per level
    print(Counter(source for tree in ens.splits() for source, _, _, _ in tree))  # numeric, onehot, ctr
    leaves = ens.leaf_index(X)  # uint8, shape (n, n_trees)
    print(leaves.shape, leaves.max())  # a tree of depth 5 has the leaves 0 .. 31
    # --8<-- [end:inside]
    assert leaves.shape == (len(X), info["n_trees"]) and leaves.max() < 32


def main() -> None:
    print(f"boxwood backends on this CPU: {', '.join(bw.backends())}")
    for task in TASKS:
        check_task(task)
    look_inside()
    print("all checks passed")


if __name__ == "__main__":
    main()
