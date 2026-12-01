"""Measure how fast boxwood predicts compared with CatBoost.

Unlike the other examples, this one trains its own, larger models: 1,000 trees on 50,000 synthetic
observations, one model per scenario (several depths, three classes, categorical features). For
each model it times boxwood's predict_margin against CatBoost's predict(prediction_type=
"RawFormulaVal") for several batch sizes and thread counts, with float32 and int8 leaves, and on
every backend of the CPU. It prints one markdown table per scenario; the number in parentheses is
the speedup over CatBoost. docs/site/reference/performance.md shows the results on one machine.

    python examples/05-benchmark/benchmark.py                       # all scenarios, a few minutes
    python examples/05-benchmark/benchmark.py depth6 categorical    # some of them
    python examples/05-benchmark/benchmark.py --quick               # small models, a few seconds

Close other programs while it runs: the times are wall-clock times, and a busy machine slows the
two libraries down by different amounts.
"""

import argparse
import time

import numpy as np
import pandas as pd
from catboost import CatBoost, Pool

import boxwood as bw

# name: (tree depth, CatBoost loss, number of categorical columns)
SCENARIOS = {
    "depth4": (4, "RMSE", 0),
    "depth6": (6, "RMSE", 0),
    "depth8": (8, "RMSE", 0),
    "multiclass3": (6, "MultiClass", 0),
    "categorical": (6, "RMSE", 4),
}


def make_data(n, n_categorical, seed=0):
    """n synthetic observations: 20 numeric columns, then n_categorical string columns of 20 values each."""
    rng = np.random.default_rng(seed)
    numeric = rng.normal(size=(n, 20)).astype(np.float32)
    y = 2 * numeric[:, 0] + numeric[:, 1] ** 2 + 0.1 * rng.normal(size=n)
    X = pd.DataFrame(numeric, columns=[f"x{i}" for i in range(20)])
    for c in range(n_categorical):
        codes = rng.integers(0, 20, size=n)
        X[f"c{c}"] = [f"v{v}" for v in codes]
        y = y + 0.5 * (codes % 5 - 2)
    return X, y


def seconds_per_call(f, calls):
    """The fastest of 5 runs of `calls` calls of f, per call. Small batches need many calls per run
    (run() makes each run predict rows_per_run observations), or the timer's resolution and the
    noise of the machine dominate."""
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(calls):
            f()
        best = min(best, (time.perf_counter() - start) / calls)
    return best


def ms(seconds):
    return f"{seconds * 1e3:.3f} ms" if seconds < 1e-2 else f"{seconds * 1e3:.1f} ms"


def run(name, n_trees, n_rows, batches, threads, rows_per_run):
    depth, loss, n_categorical = SCENARIOS[name]
    X, y = make_data(n_rows, n_categorical)
    if loss == "MultiClass":
        y = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))  # three classes of equal size
    categorical = [f"c{c}" for c in range(n_categorical)]

    # Train the CatBoost model and import it into boxwood.
    catboost_model = CatBoost(dict(iterations=n_trees, depth=depth, loss_function=loss, thread_count=8,
                                   random_seed=0, verbose=0, allow_writing_files=False))
    catboost_model.fit(X, y, cat_features=categorical or None)
    model = bw.ObliviousTreeEnsemble.from_catboost(catboost_model)

    backends = bw.backends()
    print(f"\n### {name} (depth {depth}, {loss}, {n_categorical} categorical columns, {n_trees} trees)\n")
    print("| rows | threads | leaves | CatBoost | " + " | ".join(backends) + " |")
    print("|---|---|---|---|" + "---|" * len(backends))
    for n in batches:
        X_batch = X.iloc[:n]
        # CatBoost needs a Pool to know which columns are categorical. Building it is part of its
        # prediction cost, as converting the string columns is part of boxwood's.
        catboost_input = (lambda: Pool(X_batch, cat_features=categorical)) if categorical else (lambda: X_batch)
        calls = max(1, rows_per_run // n)
        for n_threads in threads:
            if n < 10_000 and n_threads > 1:
                continue  # too few observations to share between threads
            catboost_time = seconds_per_call(lambda: catboost_model.predict(
                catboost_input(), prediction_type="RawFormulaVal", thread_count=n_threads), calls)
            model.set_threads(n_threads)
            for leaf_type in ("float32", "int8"):
                model.set_leaf_type(leaf_type)
                cells = []
                for backend in backends:
                    model.set_backend(backend)
                    t = seconds_per_call(lambda: model.predict_margin(X_batch), calls)
                    cells.append(f"{ms(t)} ({catboost_time / t:.2f}×)")
                print(f"| {n} | {n_threads} | {leaf_type} | {ms(catboost_time)} | " + " | ".join(cells) + " |",
                      flush=True)
            # Converting to int8 rounds the leaves, so re-import for the next row's float32 times.
            model = bw.ObliviousTreeEnsemble.from_catboost(catboost_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*", choices=[[], *SCENARIOS], help="the scenarios to run (default: all)")
    parser.add_argument("--quick", action="store_true", help="50 trees and 2,000 observations: checks that it runs")
    args = parser.parse_args()
    for name in args.scenarios or SCENARIOS:
        if args.quick:
            run(name, n_trees=50, n_rows=2_000, batches=[1, 2_000], threads=[1], rows_per_run=200)
        else:
            run(name, n_trees=1_000, n_rows=50_000, batches=[1, 100, 10_000, 50_000], threads=[1, 8],
                rows_per_run=20_000)


if __name__ == "__main__":
    main()
