# Prune to a split budget

The cost of a prediction is the number of split evaluations per observation: the sum of the tree depths.
`split_budget` cuts the ensemble to at most that many, then refits the leaves. Each tree keeps a prefix of its
levels (a tree cut to k levels is again an oblivious tree, with \(2^k\) leaves); a tree cut to 0 levels is
removed and its mean goes into the bias. Which levels to keep is chosen together with the leaf values; see
[Pruning](../explanations/pruning.md).

The code is from
[`examples/03-refinement/prune.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/03-refinement),
on the same drifted data as [Refit the leaf values](refit-leaves.md).

## Prune and refit

```python
--8<-- "examples/03-refinement/prune.py:prune"
```

`prune` takes the arguments of `fit` (the strategy, the holdout, the optimizer) and a budget: `split_budget`, or
`max_bytes` for the size of `to_bytes()`. Give exactly one.

## The trade-off

The script prunes every model to all, a half, a quarter and an eighth of its splits:

```text
regression: the trained model has 100 trees, 489 splits, evaluation loss 1.5830
  budget 489: 100 trees ( 0 removed), 17366 bytes, evaluation loss 0.5287
  budget 244:  52 trees (48 removed),  9704 bytes, evaluation loss 0.6048
  budget 122:  27 trees (73 removed),  5803 bytes, evaluation loss 0.7539
  budget  61:  14 trees (86 removed),  3880 bytes, evaluation loss 0.9632
binary: the trained model has 100 trees, 488 splits, evaluation loss 0.5171
  budget 488: 100 trees ( 0 removed), 17279 bytes, evaluation loss 0.4227
  budget 244:  50 trees (50 removed),  9509 bytes, evaluation loss 0.4328
  budget 122:  26 trees (74 removed),  5657 bytes, evaluation loss 0.4436
  budget  61:  13 trees (87 removed),  3734 bytes, evaluation loss 0.4429
multiclass: the trained model has 100 trees, 500 splits, evaluation loss 0.6714
  budget 500: 100 trees ( 0 removed), 43522 bytes, evaluation loss 0.5849
  budget 250:  50 trees (50 removed), 22772 bytes, evaluation loss 0.5968
  budget 125:  25 trees (75 removed), 12397 bytes, evaluation loss 0.6350
  budget  62:  14 trees (86 removed),  7064 bytes, evaluation loss 0.6780
```

Even an eighth of the splits, refit, predicts the drifted data better than the trained model with all of them.
Here the pruning keeps most trees at their full depth and removes the others; with deeper trees or a tighter
budget it also cuts trees to fewer levels. The full budget changes no structure but still refits, through the
level basis of the pruning, so its loss differs a little from that of `fit`.

!!! note "The budget is a hard limit"
    The pruned model is kept even when its holdout loss is worse than that of the unpruned model. A fit with
    a holdout only falls back to its own start, which is the pruned model before the leaf refit.

Next: [Update a model online](online-update.md).
