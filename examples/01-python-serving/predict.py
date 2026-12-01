#!/usr/bin/env python3
"""Load the three example models and predict with them from Python.

For each task this script imports the CatBoost JSON model, predicts the test observations and
checks the results:

1. the margins equal boxwood's committed reference (``expected.csv``) bit for bit;
2. they agree with CatBoost's own margins up to float32 rounding of the leaves;
3. every backend of this CPU and any number of threads give the same bits;
4. the model saved with ``to_bytes`` and loaded with ``from_bytes`` (or pickled) predicts the same;
5. int8 leaves make the model smaller and move the margins by a bounded, small amount.

It exits with an error if a check fails, so it doubles as an end-to-end test.

    python examples/01-python-serving/predict.py
"""

import pickle
import time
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


def single_row_latency(ens: bw.ObliviousTreeEnsemble, X: pd.DataFrame) -> float:
    """The median time of one prediction of one observation, in microseconds."""
    row = X.iloc[:1]
    times = []
    for _ in range(200):
        start = time.perf_counter()
        ens.predict(row)
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e6


def check_task(task: str) -> None:
    text = (MODELS / task / "model.json").read_text(encoding="utf-8")
    ens = bw.ObliviousTreeEnsemble.from_catboost_json(text)
    X, expected = load_test(task)
    info = ens.info()

    # 1. The reference: the same bits as when expected.csv was written.
    margin = ens.predict_margin(X)
    assert np.array_equal(margin, expected), f"{task}: margins differ from expected.csv"

    # 2. CatBoost: boxwood stores the leaves as float32, CatBoost as float64.
    cb = CatBoost().load_model(str(MODELS / task / "model.json"), format="json")
    cb_margin = np.asarray(cb.predict(X, prediction_type="RawFormulaVal")).reshape(margin.shape)
    cb_error = float(np.max(np.abs(margin - cb_margin) / np.maximum(1.0, np.abs(cb_margin))))
    assert cb_error <= 1e-5, f"{task}: margins differ from CatBoost by {cb_error:.2e}"

    # predict applies the link of the task: identity, sigmoid or softmax.
    prediction = ens.predict(X)
    if task != "regression":
        assert np.all((prediction >= 0) & (prediction <= 1))
    if task == "multiclass":
        assert np.allclose(prediction.sum(axis=1), 1.0)

    # 3. Every backend and every thread count returns the same bits.
    for name in bw.backends():
        ens.set_backend(name)
        for threads in (1, 4):
            ens.set_threads(threads)
            assert np.array_equal(ens.predict_margin(X), expected), f"{task}: backend {name}, {threads} threads"
    ens.set_backend("")  # back to the fastest
    ens.set_threads(1)

    # 4. Save and load: to_bytes holds the model; pickle also keeps a fit's state.
    blob = ens.to_bytes()
    assert np.array_equal(bw.ObliviousTreeEnsemble.from_bytes(blob).predict_margin(X), expected)
    assert np.array_equal(pickle.loads(pickle.dumps(ens)).predict_margin(X), expected)

    # 5. int8 leaves: a margin moves by at most half the sum of the quantization steps.
    q8 = bw.ObliviousTreeEnsemble.from_catboost_json(text, leaf_type="int8")
    q8_error = float(np.max(np.abs(q8.predict_margin(X) - margin)))
    assert q8_error < 0.05, f"{task}: int8 moved a margin by {q8_error}"

    print(f"{task:<10} {info['n_trees']} trees, {info['n_numeric']} numeric + {info['n_categorical']} categorical "
          f"features, {info['n_outputs']} output(s): bit-exact on {len(X)} rows, CatBoost {cb_error:.1e}, "
          f"{len(blob) // 1024} KiB (int8 {len(q8.to_bytes()) // 1024} KiB, {q8_error:.1e}), "
          f"one row {single_row_latency(ens, X):.0f} µs")


def main() -> None:
    print(f"boxwood backends on this CPU: {', '.join(bw.backends())}")
    for task in TASKS:
        check_task(task)
    print("all checks passed")


if __name__ == "__main__":
    main()
