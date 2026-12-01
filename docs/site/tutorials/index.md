# Tutorials

The tutorials walk through the examples in the repository's
[`examples/`](https://github.com/sbuschjaeger/boxwood/tree/main/examples) folder. The code on these pages is
included from those scripts, and the tests run the scripts on every change, so the code here runs as shown.

1. [Import a CatBoost model and predict](import-and-predict.md): regression, binary and multiclass models with
   numeric and categorical features, the comparison with CatBoost, and a look inside the imported model.
2. [Refit the leaf values](refit-leaves.md): keep CatBoost's trees, fit all leaf values together to new data,
   with a strength chosen on a holdout.
3. [Prune to a split budget](prune.md): make the model cheaper to evaluate while refitting it.
4. [Update a model online](online-update.md): follow a drifting target window by window.
5. [Fast inference](fast-inference.md): backends, threads, int8 leaves and single observations.

## The models

All tutorials use the three models in `examples/models`, one per task: `regression`, `binary` and `multiclass`
(three classes). Each has 100 trees of depth 5 on eight features: six numeric ones, `x0` to `x5` (5% of `x5`
missing), and two categorical ones, `color` with four values, which CatBoost one-hot encodes, and `city` with
twelve, which CatBoost encodes with CTR statistics (also of the combination with `color`).

Each model directory holds the CatBoost model (`model.json`), the data it was trained on (`train.csv`), data from
after a change of the target (`new.csv`: `x0` counts more and the effects of the cities are reversed), test
observations with edge cases (`test.csv`) and boxwood's margins of them (`expected.csv`). They were made by
[`examples/00-prerequisites/train_models.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/00-prerequisites),
with these CatBoost parameters:

```python
--8<-- "examples/00-prerequisites/train_models.py:params"
```

To run the scripts, install boxwood (`pip install .` in the repository), which also installs CatBoost, numpy and
pandas, and start them from the repository root, for example `python examples/03-refinement/fit.py`.
