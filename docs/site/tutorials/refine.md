# Refine a model to new data

CatBoost builds its trees greedily. Each new tree's leaves are fit once, given the trees before it, and never
change again. boxwood keeps CatBoost's splits and refits **all leaf values together**. With the splits fixed, the
model is linear in the leaf values, so this is a convex problem, which boxwood solves in float64. See
[Refitting the leaves](../explanations/leaf-fit.md) for the details.

A common use is new data. The world changed after training: the trees still split on the right features, but
their leaf values are off. The example models were trained on `train.csv`. In `new.csv`, `x0` counts more and the
effects of the cities are reversed.

This tutorial goes through
[`examples/03-refinement/refine.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/03-refinement).
The script adapts the regression model to `new.csv` in three ways: a refit, a pruned refit, and online updates.

```bash
python examples/03-refinement/refine.py
```

## The script

```python
--8<-- "examples/03-refinement/refine.py"
```

It prints the RMSE on the evaluation part of the new data:

```text
1. the trained model on the new data: loss 1.583
2. refit: loss 0.545 (penalty chosen on the holdout: 0.1)
3. pruned to 244 of 489 splits: loss 0.605, 9 KiB instead of 16 KiB
4. online, windows of 150 observations: loss of the frozen / the updated model
   window  1: 1.666 / 1.666
   window  2: 1.767 / 0.899
   window  3: 1.544 / 0.605
   window  4: 1.712 / 0.565
   window  5: 1.574 / 0.469
   window  6: 1.466 / 0.554
   window  7: 1.595 / 0.472
   window  8: 1.578 / 0.536
   window  9: 1.477 / 0.487
   window 10: 1.652 / 0.531
```

The refit has the same 100 trees and the same splits as the trained model. Only the leaf values and the bias
changed, in a fraction of a second, and the error dropped to a third.

## 2. Refit the leaves: `fit`

`fit` minimises

\[
J(w, b) = \frac{1}{\sum_i s_i} \sum_i s_i \,\ell\big(y_i, F(x_i)\big) + \frac{\lambda}{2} \lVert w - a \rVert^2,
\]

where:

- \(w\) are all leaf values and \(b\) is the bias;
- \(s_i\) are the sample weights (`sample_weight=`);
- \(\ell\) is the loss of the task: squared error, logistic or softmax;
- \(a\) is the **anchor**, the leaf values at the start (here CatBoost's).

A large \(\lambda\) keeps the model close to CatBoost; a small one trusts the new data more. Regression is fit on
\(y / \operatorname{std}(y)\), so \(\lambda\) means the same for every scale of \(y\).

The strategy picks \(\lambda\):

| strategy | what it does | needs a holdout |
|---|---|---|
| `"path"` (default) | \(\lambda = 10^2, 10^1, \dots, 10^{-4}\), each a fit from the imported leaves; keeps the run with the best holdout loss and stops after two \(\lambda\) without improvement | yes |
| `"early_stop"` | one run with a small \(\lambda\) (default \(10^{-4}\)), keeps the iterate with the best holdout loss | yes |
| `"fixed"` | one run with `lam` (default 1), no holdout | no |

**Never worse than the start.** With a holdout, every strategy compares its best run with the model it started
from. If no run has a lower holdout loss, the model stays exactly as it was, and the report says `no_gain =
True`. So a fit with a holdout never makes a model worse on that holdout.

**The report.** `fit_report_` holds the chosen `lambda` and one entry per step of the path, each with its holdout
loss and number of iterations. `lambda_` keeps the chosen \(\lambda\) for later calls of `update`.

**Optimizers.** The default optimizer, `optimizer="tree_newton"`, cycles over the trees and takes an exact Newton
step per tree. This works because each observation is in exactly one leaf of a tree, so the curvature of a
tree's leaves is diagonal. `"adam"` and `"gradient_descent"` are the alternatives.

**Classification.**
- **Binary:** the loss is the logistic loss, and `y` holds 0/1 labels (or probabilities).
- **Multiclass:** the loss is the softmax cross-entropy, and `y` holds the labels `0 .. K-1` (or an `(n, K)` array
  of probabilities).

Change `TASK` in the script to see it.

**int8 leaves.** A model with int8 leaves refits the same way: the fit computes in float64 and stores the result
as int8.

## 3. Prune to a budget: `prune`

The cost of a prediction is the number of split evaluations per observation, which is the sum of the tree depths.
`prune(..., split_budget=k)` cuts the ensemble to at most `k` splits and then refits the leaves like `fit`. It
takes the same arguments as `fit`. `max_bytes=` instead limits the size of `to_bytes()`; give exactly one of the
two.

Each tree keeps a prefix of its levels. A tree cut to \(k\) levels is again an oblivious tree, with \(2^k\)
leaves. A tree cut to 0 levels is removed, and its mean goes into the bias. Which levels to keep is chosen
together with the leaf values; see [Pruning](../explanations/pruning.md). In the run above, half the splits,
refit, still predict the new data far better than the trained model with all of them.

!!! note "The budget is a hard limit"
    The pruned model is kept even when its holdout loss is worse than that of the unpruned model. A fit with a
    holdout only falls back to its own start, which is the pruned model before the leaf refit.

## 4. Update online: `update`

Data that arrives over time often drifts, and retraining the trees for every window is expensive. `update` keeps
the trees and moves only the leaf values and the bias towards the newest window. Each call minimises the fit
objective on the window, anchored at the current leaves:

\[
J(w, b) = \frac{1}{n_{\text{window}}} \sum_{i \in \text{window}} \ell\big(y_i, F(x_i)\big)
          + \frac{\lambda}{2} \lVert w - w_{\text{before}} \rVert^2 .
\]

\(\lambda\) says how far one window may move the model:
- A large \(\lambda\) changes little per window and lags behind the drift.
- A small one follows the newest window closely, noise included.

Without `lam`, `update` uses the \(\lambda\) of the last `fit`, or 1 if there was none.

`steps` is the number of iterations of the optimizer per window. With Tree-Newton, one iteration is a cycle over
the trees.

The script predicts each window before it learns it, so the losses are the errors a user would see. The first
window comes before any update, so both models give the same loss there. After a few windows, the updated
model's loss is a third of the frozen one's.

Updating a model on data larger than memory is in [Fit on data larger than memory](../how-to/large-data.md).
