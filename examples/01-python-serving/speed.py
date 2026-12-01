#!/usr/bin/env python3
"""Time prediction: CatBoost against boxwood, the backends, threads, int8 leaves, single rows.

Uses the regression model on 50,000 observations (``train.csv`` repeated 25 times). The times
depend on the machine and on what else runs on it; the script checks only that every variant
returns the same bits (int8: a bounded change). The docs include the sections between the
``--8<--`` markers.

    python examples/01-python-serving/speed.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoost

import boxwood as bw

MODEL = Path(__file__).resolve().parents[1] / "models" / "regression"


# --8<-- [start:timer]
def best_ms(f, repeat: int = 5) -> float:
    """The fastest of `repeat` calls of f, in milliseconds."""
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - start)
    return 1e3 * best
# --8<-- [end:timer]


def main() -> None:
    # --8<-- [start:setup]
    train = pd.read_csv(MODEL / "train.csv", dtype={"color": str, "city": str}).drop(columns="y")
    X = pd.concat([train] * 25, ignore_index=True)  # 50,000 observations
    cb = CatBoost().load_model(str(MODEL / "model.json"), format="json")
    ens = bw.ObliviousTreeEnsemble.from_catboost(cb)

    print(f"CatBoost {best_ms(lambda: cb.predict(X, prediction_type='RawFormulaVal', thread_count=1)):.1f} ms")
    print(f"boxwood  {best_ms(lambda: ens.predict_margin(X)):.1f} ms")
    # --8<-- [end:setup]

    # --8<-- [start:backends]
    base = ens.predict_margin(X)
    for name in bw.backends():  # fastest first
        ens.set_backend(name)
        print(f"{name:<12} {best_ms(lambda: ens.predict_margin(X)):.1f} ms")
        assert np.array_equal(ens.predict_margin(X), base)  # bit-identical
    ens.set_backend("")  # back to the fastest
    # --8<-- [end:backends]

    # --8<-- [start:threads]
    ens.set_threads(4)  # starts three worker threads, which wait between calls
    print(f"4 threads    {best_ms(lambda: ens.predict_margin(X)):.1f} ms")
    assert np.array_equal(ens.predict_margin(X), base)  # the result does not depend on the threads
    ens.set_threads(1)
    # --8<-- [end:threads]

    # --8<-- [start:int8]
    ens.set_leaf_type("int8")
    print(f"int8 leaves  {best_ms(lambda: ens.predict_margin(X)):.1f} ms")
    change = float(np.max(np.abs(ens.predict_margin(X) - base)))
    print(f"largest change of a margin {change:.3f}")
    ens.set_leaf_type("float32")  # the dequantized values, not the original ones
    # --8<-- [end:int8]
    assert change < 0.05

    # --8<-- [start:single]
    row = X.iloc[:1]
    print(f"one row: CatBoost {1e3 * best_ms(lambda: cb.predict(row, prediction_type='RawFormulaVal'), 50):.0f} µs, "
          f"boxwood {1e3 * best_ms(lambda: ens.predict_margin(row), 50):.0f} µs")
    # --8<-- [end:single]
    print("all checks passed")


if __name__ == "__main__":
    main()
