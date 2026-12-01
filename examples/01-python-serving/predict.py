"""Serve a CatBoost model with boxwood from Python.

The script walks through the steps of serving a model: import it from CatBoost, predict, compare
the result and the speed with CatBoost, use more threads, shrink the model with int8 leaves, and
save it for deployment. It uses the binary classifier of examples/models; change TASK to
"regression" or "multiclass" to run the same steps on the other models.

    python examples/01-python-serving/predict.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoost

import boxwood as bw

TASK = "binary"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / TASK


def best_ms(f, repeat=5):
    """Run f `repeat` times and return the fastest run in milliseconds."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return 1e3 * min(times)


# 1. Import the model.
# CatBoost saves a model as JSON with model.save_model(path, format="json"). boxwood reads that file
# (or takes a CatBoost object directly with ObliviousTreeEnsemble.from_catboost(model)).
model = bw.ObliviousTreeEnsemble.from_catboost_json((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
info = model.info()
print(f"1. imported a {info['task']} model: {info['n_trees']} trees, "
      f"{info['n_numeric']} numeric and {info['n_categorical']} categorical features")

# 2. Predict.
# The input is a DataFrame with the columns the model was trained on: here six numeric columns
# x0..x5 and two string columns, color and city. NaN marks a missing value. predict() returns
# probabilities for a classifier, predict_margin() the raw sum of the trees (CatBoost's
# "RawFormulaVal"). Both return one row per observation and one column per output.
X = pd.read_csv(MODEL_DIR / "test.csv", dtype={"color": str, "city": str}).drop(columns="y")
probability = model.predict(X)
margin = model.predict_margin(X)
print(f"2. predicted {len(X)} observations; the first three probabilities: {probability[:3, 0].round(3)}")

# 3. Compare with CatBoost.
# boxwood stores the leaf values as float32, CatBoost as float64, so the margins agree up to float32
# rounding (about 1e-7 relative to the margin).
catboost_model = CatBoost().load_model(str(MODEL_DIR / "model.json"), format="json")
catboost_margin = catboost_model.predict(X, prediction_type="RawFormulaVal").reshape(margin.shape)
print(f"3. largest difference to CatBoost's margins: {np.max(np.abs(margin - catboost_margin)):.1e}")

# 4. Time it.
# 50,000 observations (the training data repeated), one thread each. Small batches are dominated by
# the call itself, so single observations are timed separately.
train = pd.read_csv(MODEL_DIR / "train.csv", dtype={"color": str, "city": str}).drop(columns="y")
X_large = pd.concat([train] * 25, ignore_index=True)
cb_ms = best_ms(lambda: catboost_model.predict(X_large, prediction_type="RawFormulaVal", thread_count=1))
bw_ms = best_ms(lambda: model.predict_margin(X_large))
print(f"4. 50,000 observations: CatBoost {cb_ms:.1f} ms, boxwood {bw_ms:.1f} ms")
one = X.iloc[:1]
cb_us = 1e3 * best_ms(lambda: catboost_model.predict(one, prediction_type="RawFormulaVal"), repeat=50)
bw_us = 1e3 * best_ms(lambda: model.predict_margin(one), repeat=50)
print(f"   one observation:       CatBoost {cb_us:.0f} µs, boxwood {bw_us:.0f} µs")

# 5. Backends and threads.
# boxwood picks the fastest backend of the CPU (AVX-512, AVX2 or NEON; scalar everywhere). All of
# them return exactly the same numbers, as does any number of threads; they differ only in speed.
print("5. 50,000 observations per backend and with more threads:")
for backend in bw.backends():
    model.set_backend(backend)
    print(f"   {backend:<12} {best_ms(lambda: model.predict_margin(X_large)):.1f} ms")
model.set_backend("")  # "" selects the fastest again
model.set_threads(4)  # starts worker threads that stay alive between calls
print(f"   4 threads    {best_ms(lambda: model.predict_margin(X_large)):.1f} ms")
model.set_threads(1)

# 6. int8 leaves.
# Storing each leaf as one byte instead of four makes the model smaller and, on AVX-512 and NEON,
# faster. The margins move by at most half a quantization step per tree.
small = bw.ObliviousTreeEnsemble.from_catboost_json((MODEL_DIR / "model.json").read_text(encoding="utf-8"),
                                                    leaf_type="int8")
change = np.max(np.abs(small.predict_margin(X) - margin))
print(f"6. int8 leaves: {best_ms(lambda: small.predict_margin(X_large)):.1f} ms, "
      f"{len(small.to_bytes()) // 1024} KiB instead of {len(model.to_bytes()) // 1024} KiB, "
      f"largest change of a margin {change:.3f}")

# 7. Save and load.
# to_bytes() is the compact binary form of the model. Load it with from_bytes(), in Python or in
# C++, without CatBoost and without the JSON file. pickle works too.
blob = model.to_bytes()
loaded = bw.ObliviousTreeEnsemble.from_bytes(blob)
print(f"7. saved {len(blob) // 1024} KiB; the loaded model predicts the same: "
      f"{np.array_equal(loaded.predict_margin(X), margin)}")
