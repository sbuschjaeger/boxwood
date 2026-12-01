# Benchmark against CatBoost

[`examples/05-benchmark/benchmark.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/05-benchmark) measures `predict_margin` against CatBoost's `predict(prediction_type="RawFormulaVal")`
on the same model, for several scenarios:

```bash
python examples/05-benchmark/benchmark.py                       # all scenarios, a few minutes
python examples/05-benchmark/benchmark.py depth6 categorical    # some of them
python examples/05-benchmark/benchmark.py --quick               # small models: checks that it runs
```

| scenario | model |
|---|---|
| `depth4`, `depth6`, `depth8` | regression, 1,000 trees of that depth, 20 numeric features |
| `multiclass3` | 3 classes, depth 6 |
| `categorical` | regression, depth 6, 20 numeric and 4 categorical columns (CatBoost builds several hundred CTR features from them) |

Each scenario trains its CatBoost model on 50,000 synthetic observations (8 threads) and then times batches of 1, 100,
10,000 and 50,000 observations with 1 and 8 threads, with float32 and with int8 leaves, for every backend of the CPU.
A time is the best of 5 runs; small batches are timed over many calls. The output is one markdown table per
scenario, with the speedup over CatBoost in parentheses.

For a fair comparison both libraries get the same number of threads, and CatBoost's time for a categorical
model includes building its `Pool` (it needs one to know the categorical columns), as boxwood's includes the
conversion of the string columns.

The results on one machine are in [Performance](../reference/performance.md).

!!! tip
    Close other work while benchmarking: the times are best-of-5 wall-clock times, and a busy machine makes
    both libraries slower by different amounts.
