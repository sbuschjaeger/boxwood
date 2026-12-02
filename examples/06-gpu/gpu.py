"""Predict and refit with boxwood on a CUDA GPU.

With set_backend("cuda") the GPU evaluates the trees of every prediction and runs the passes over
the observations of fit(), prune() and update(). The CPU still reads the input and encodes the
features, exactly as for the CPU backends, so the predictions are bit for bit the same. This
script shows that, times both, and refits the model on the GPU. It uses the binary classifier of
examples/models; change TASK to "regression" or "multiclass" for the other models.

It needs boxwood built with the CUDA backend (see docs/site/how-to/gpu.md) and a CUDA GPU:

    python examples/06-gpu/gpu.py
"""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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


# 1. Check that there is a GPU.
# bw.backends() lists "cuda" last if boxwood was built with CUDA and the machine has a CUDA device.
# It is never the default: a GPU call costs more than a CPU call for a few observations.
print(f"1. backends: {bw.backends()}")
if "cuda" not in bw.backends():
    print("   no CUDA backend: build boxwood with -DBOXWOOD_CUDA=ON on a machine with a CUDA GPU")
    sys.exit(0)

# 2. Predict on the CPU and on the GPU.
# set_backend("cuda") moves the trees to the GPU at the first call and keeps them there. The margins
# are the same bits as on the CPU: both add the same float32 leaf values to a float64 sum in tree
# order.
model = bw.ObliviousTreeEnsemble.from_catboost_json((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
X = pd.read_csv(MODEL_DIR / "test.csv", dtype={"color": str, "city": str}).drop(columns="y")
cpu_margin = model.predict_margin(X)
model.set_backend("cuda")
gpu_margin = model.predict_margin(X)
print(f"2. {len(X)} observations, the GPU's margins equal the CPU's: {np.array_equal(gpu_margin, cpu_margin)}")

# 3. Time it.
# A GPU call has a fixed cost of tens of microseconds (copying the data there and back, starting the
# kernels), so it pays off for large batches of large models. This model has only 100 trees and two
# string features: most of a call is reading the input and encoding it on the CPU, which more CPU
# threads speed up. With thousands of trees the GPU's share of the work, and its advantage, grows.
train = pd.read_csv(MODEL_DIR / "train.csv", dtype={"color": str, "city": str}).drop(columns="y")
X_large = pd.concat([train] * 100, ignore_index=True)  # 200,000 observations
one = X.iloc[:1]
print("3. time per call:")
for backend, threads in (("", 1), ("", 8), ("cuda", 8)):
    model.set_backend(backend)
    model.set_threads(threads)  # the CPU threads that encode the features
    name = f"{'cuda' if backend else bw.backends()[0]}, {threads} thread{'s' if threads > 1 else ''}"
    print(f"   {name:<16} 200,000 observations {best_ms(lambda: model.predict_margin(X_large)):6.1f} ms, "
          f"one observation {1e3 * best_ms(lambda: model.predict_margin(one), repeat=50):5.0f} µs")
model.set_threads(1)

# 4. Refit on the GPU.
# fit() with the CUDA backend computes the leaf index of every observation once, copies them to the
# GPU and runs every pass of the optimizer there. The sums over the observations run in another
# order than on the CPU, so the result differs from the CPU's in the last bits; it is the same on
# every run.
new = pd.read_csv(MODEL_DIR / "new.csv", dtype={"color": str, "city": str})
X_new, y_new = new.drop(columns="y"), new["y"].to_numpy()
refits = {}
for backend in ("", "cuda"):
    refit = copy.deepcopy(model)
    refit.set_backend(backend)
    refits[backend] = refit.fit(X_new[:750], y_new[:750], X_new[750:1125], y_new[750:1125], strategy="path")
cpu_report, gpu_report = refits[""].fit_report_, refits["cuda"].fit_report_
print(f"4. refit on the GPU: penalty {gpu_report['lambda']:g} (CPU: {cpu_report['lambda']:g}), holdout loss "
      f"{gpu_report['holdout_loss']:.6f}, {abs(gpu_report['holdout_loss'] - cpu_report['holdout_loss']):.0e} "
      "from the CPU's")

# 5. The backend is not part of the model.
# to_bytes() and pickle save the model only; a loaded model starts on the best CPU backend. The GPU
# refit saves the leaves it found, which predict the same on every backend.
loaded = bw.ObliviousTreeEnsemble.from_bytes(refits["cuda"].to_bytes())
same = np.array_equal(loaded.predict_margin(X), refits["cuda"].predict_margin(X))
print(f"5. the saved GPU refit, loaded on the CPU, predicts the same: {same}")
