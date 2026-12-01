# Tutorials

The tutorials walk through the examples in the repository's
[`examples/`](https://github.com/sbuschjaeger/boxwood/tree/main/examples) folder. Each tutorial shows one
example file in full and explains it step by step. The tests run every example on every change, so the code on
these pages runs as shown.

1. [Serve a model from Python](serve-python.md): import a CatBoost model, predict, compare with CatBoost, and
   measure the speed of the backends, threads and int8 leaves. Then save the model.
2. [Refine a model to new data](refine.md): refit the leaf values to new data, prune the model to a budget, and
   update it online.

The how-to guides cover the other examples: [C++](../how-to/cpp.md),
[a microcontroller](../how-to/microcontroller.md) and [the benchmark](../how-to/benchmark.md).

## The models

All examples use the three models in `examples/models`, one per task: `regression`, `binary` and `multiclass`
(three classes). Each has 100 trees of depth 5 on eight features:

- six numeric ones, `x0` to `x5` (5% of `x5` missing);
- `color`, with four values, which CatBoost one-hot encodes;
- `city`, with twelve values, which CatBoost encodes with CTR statistics (also of the combination with `color`).

Each model directory holds these files:

| File | Content |
|---|---|
| `model.json` | the CatBoost model |
| `train.csv` | the data the model was trained on |
| `new.csv` | data from after a change of the target: `x0` counts more and the effects of the cities are reversed |
| `test.csv` | test observations, with edge cases |
| `expected.csv` | boxwood's margins of the test observations |

[`examples/00-prerequisites/train_models.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/00-prerequisites)
made them.

To run the examples, install boxwood (`pip install .` in the repository), which also installs CatBoost, numpy and
pandas. Start them from the repository root, for example `python examples/01-python-serving/predict.py`.
