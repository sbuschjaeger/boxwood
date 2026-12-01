# 03 — Refine a model to new data

The models were trained on `train.csv`; `new.csv` has the same features after the target changed (x0
counts more, the city effects reversed). [`refine.py`](refine.py) adapts each model to the new data
without retraining: refinement keeps every split and changes only the leaf values and the bias.

```bash
python examples/03-refinement/refine.py
```

```text
evaluation loss on new data (RMSE for regression, log loss for the classifiers; lower is better)
regression model 1.5830  fit 0.5452  prune 0.6048  update 0.4977  int8 0.5457  (penalty 0.1, 489 -> 244 splits, 16 -> 8 KiB)
binary     model 0.5171  fit 0.4258  prune 0.4328  update 0.4127  int8 0.4258  (penalty 0.1, 488 -> 244 splits, 16 -> 8 KiB)
multiclass model 0.6714  fit 0.5807  prune 0.5968  update 0.5692  int8 0.5807  (penalty 0.1, 500 -> 250 splits, 42 -> 14 KiB)
all checks passed
```

| Column | Call | What it does |
|---|---|---|
| `model` | — | The model as trained, on the new data |
| `fit` | `fit(X, y, X_holdout, y_holdout, strategy="path")` | Refits every leaf; tries penalties from strong to weak and keeps the best on the holdout |
| `prune` | `prune(..., split_budget=n_splits // 2)` | Cuts the trees to half the split evaluations per observation, then refits |
| `update` | `update(X_batch, y_batch, steps=3, lam=1.0)` per batch of 150 | Adapts the leaves batch by batch, for data that arrives over time |
| `int8` | `from_catboost_json(text, leaf_type="int8")`, then `fit` | The refit with int8 leaves |

`new.csv` is cut in three: 750 observations to fit on, 375 as the holdout, 375 to evaluate on;
`update` streams the first two parts. The script fails if any of the four does not beat the trained
model on the evaluation part.
