# Refit the leaf values

CatBoost builds its trees greedily: each new tree's leaves are fit once, given the trees before it, and never
change again. boxwood keeps CatBoost's splits and refits **all leaf values together**. With the splits fixed, the
model is linear in the leaf values, so this is a convex problem that boxwood solves in float64. See
[Refitting the leaves](../explanations/leaf-fit.md) for the details.

A common use is new data: the world changed after training, and the trees still split on the right features, but
their leaf values are off. The example models were trained on `train.csv`; in `new.csv` the target depends more
on `x0` and the effects of the cities are reversed. The code is from
[`examples/03-refinement`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/03-refinement): `data.py`
cuts `new.csv` into 750 observations to fit on, 375 as the holdout and 375 to evaluate on, and `fit.py` refits.

## Refit with the penalty path

```python
--8<-- "examples/03-refinement/fit.py:path"
```

The evaluation loss (RMSE for regression, log loss for the classifiers) of the trained model and of the refit:

| model | trained | refit |
|---|---|---|
| regression | 1.5830 | 0.5452 |
| binary | 0.5171 | 0.4258 |
| multiclass | 0.6714 | 0.5807 |

The same 100 trees and the same splits; only the leaf values and the bias changed, in a fraction of a second.

## What the fit does

The fit minimises

\[
J(w, b) = \frac{1}{\sum_i s_i} \sum_i s_i \,\ell\big(y_i, F(x_i)\big) + \frac{\lambda}{2} \lVert w - a \rVert^2,
\]

where \(w\) are all leaf values, \(b\) the bias, \(s_i\) the sample weights, \(\ell\) the loss of the task
(squared error, logistic, softmax) and \(a\) the **anchor**: the leaf values at the start, here CatBoost's. A
large \(\lambda\) keeps the model close to CatBoost; a small one trusts the new data more. Regression is fit on
\(y / \operatorname{std}(y)\), so \(\lambda\) has the same meaning for every scale of \(y\).

The strategy picks \(\lambda\):

| strategy | what it does | needs a holdout |
|---|---|---|
| `"path"` | \(\lambda = 10^2, 10^1, \dots, 10^{-4}\), each a fit from the imported leaves; keeps the run with the best holdout loss and stops after two \(\lambda\) without improvement | yes |
| `"early_stop"` | one run with a small \(\lambda\) (default \(10^{-4}\)), keeps the iterate with the best holdout loss | yes |
| `"fixed"` | one run with `lam` (default 1), no holdout | no |

The report shows each step of the path:

```python
--8<-- "examples/03-refinement/fit.py:report"
```

```text
  lambda 0.1, no_gain False; the path:
    lambda 100     holdout loss 0.1251  2 steps
    lambda 10      holdout loss 0.0868  2 steps
    lambda 1       holdout loss 0.0271  4 steps
    lambda 0.1     holdout loss 0.0146  7 steps
    lambda 0.01    holdout loss 0.0176  6 steps
    lambda 0.001   holdout loss 0.0253  4 steps
```

For the regression model the holdout loss falls until \(\lambda = 0.1\) and rises after it: below that, the leaves
start to fit the noise of the 750 observations. The path stops after two \(\lambda\) without improvement. (The
losses are in the units of the fit: half the squared error of \(y / \operatorname{std}(y)\).)

## Never worse than the start

With a holdout, every strategy compares its best run with the model it started from. If no run has a lower
holdout loss, the model stays exactly as it was and the report says `no_gain = True`. So a fit with a holdout
does not make a model worse on that holdout.

## The other strategies and optimizers

```python
--8<-- "examples/03-refinement/fit.py:strategies"
```

| model | trained | path | fixed (\(\lambda = 1\)) | early_stop | path with Adam |
|---|---|---|---|---|---|
| regression | 1.5830 | 0.5452 | 0.7779 | 0.7327 | 0.8378 |
| binary | 0.5171 | 0.4258 | 0.4654 | 0.5171 | 0.4261 |
| multiclass | 0.6714 | 0.5807 | 0.6155 | 0.6714 | 0.5870 |

`early_stop` starts with \(\lambda = 10^{-4}\), and for both classifiers already its first step fits the 750
observations so closely that the holdout loss rises: no step beats the start, so it keeps the trained model
(`no_gain`), which is why its loss equals the trained model's. On this little data the path's stronger
\(\lambda\) is the better choice.

The default optimizer, `"tree_newton"`, cycles over the trees and takes an exact Newton step per tree: each
observation is in exactly one leaf of a tree, so the curvature of a tree's leaves is diagonal. `"adam"` and
`"gradient_descent"` are the alternatives; on these models the path with Adam ends at a higher loss than with
Tree-Newton, for regression clearly.

## Int8 leaves

A model with int8 leaves refits the same way: the fit computes in float64 and stores the result as int8.

```python
--8<-- "examples/03-refinement/fit.py:int8"
```

Its evaluation losses (0.5457, 0.4258, 0.5807) are those of the float32 refit to three digits, at half to a third
of the bytes.

## Classification

Classification works the same way; the loss is the logistic loss (binary) or the softmax cross-entropy
(multiclass), and the margins are fit directly. Binary `y` holds 0/1 labels (or probabilities); multiclass `y`
holds the labels `0 .. K-1` or an `(n, K)` array of probabilities.

`fit` changes the ensemble and returns it; the report is `fit_report_`. The lambda of the chosen run is kept in
`lambda_` and used by `update`; with `no_gain`, it is the lambda of the best run. The strategies are Python: each
fit of the C++ core is for one λ, `fit` compares them.

Next: [Prune to a split budget](prune.md).
