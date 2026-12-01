# 03: Refine a model to new data

The models were trained on `train.csv`. In `new.csv` the target has changed. [`refine.py`](refine.py) adapts the
regression model to the new data without retraining, in three ways:

- `fit`: refit all leaf values;
- `prune`: halve the number of splits and refit;
- `update`: learn online, window by window.

```bash
python examples/03-refinement/refine.py
```

The tutorial [Refine a model to new data](../../docs/site/tutorials/refine.md) explains every step.
