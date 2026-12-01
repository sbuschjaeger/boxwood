# 03 — Refine a model to new data

The models were trained on `train.csv`; `new.csv` has the same features after the target changed (x0
counts more, the city effects reversed). These scripts adapt each model to the new data without
retraining: refinement keeps every split and changes only the leaf values and the bias.
[`data.py`](data.py) cuts `new.csv` into 750 observations to fit on, 375 as the holdout and 375 to
evaluate on.

| Script | Call | Tutorial |
|---|---|---|
| [`fit.py`](fit.py) | `fit(X, y, X_holdout, y_holdout, strategy="path")`, the other strategies, Adam, int8 | [Refit the leaf values](../../docs/site/tutorials/refit-leaves.md) |
| [`prune.py`](prune.py) | `prune(..., split_budget=...)` at four budgets | [Prune to a split budget](../../docs/site/tutorials/prune.md) |
| [`update.py`](update.py) | `update(X_window, y_window, steps=3, lam=...)` window by window | [Update a model online](../../docs/site/tutorials/online-update.md) |

```bash
python examples/03-refinement/fit.py
```

```text
evaluation loss on the drifted data (RMSE for regression, log loss for the classifiers)
regression model 1.5830  path 0.5452  fixed 0.7779  early_stop 0.7327  adam 0.8378  int8 0.5457
...
```

Each script fails if refinement does not beat the trained model where it should: `fit.py` for the path
refit (float32 and int8), `prune.py` for half the splits, `update.py` for the last three windows.
