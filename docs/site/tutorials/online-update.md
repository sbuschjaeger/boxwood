# Update a model online

Data that arrives over time often drifts: the relation between features and target changes. Retraining the trees
for every window is expensive. `update` keeps the trees and moves only the leaf values and the bias towards the
newest window.

Each call minimises the fit objective on the window, anchored at the current leaves:

\[
J(w, b) = \frac{1}{n_{\text{window}}} \sum_{i \in \text{window}} \ell\big(y_i, F(x_i)\big)
          + \frac{\lambda}{2} \lVert w - w_{\text{before}} \rVert^2 .
\]

\(\lambda\) says how far one window may move the model: a large \(\lambda\) changes little per window; a small
one follows the newest window closely and forgets fast. Without `lam`, `update` uses the strength of the last
`fit` (`lambda_`), or 1 if there was none.

## A drifting stream

The code is from
[`examples/03-refinement/update.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/03-refinement).
The drifted observations of `new.csv` arrive as ten windows of 150. Each window is first predicted, which is the
error a user sees, and then used to update the live model; a frozen copy shows the model without updates:

```python
--8<-- "examples/03-refinement/update.py:stream"
```

The loss per window, frozen / updated:

```text
regression: loss per window, frozen / updated
  1.67/1.67  1.77/0.90  1.54/0.61  1.71/0.56  1.57/0.47  1.47/0.55  1.59/0.47  1.58/0.54  1.48/0.49  1.65/0.53
binary: loss per window, frozen / updated
  0.50/0.50  0.53/0.48  0.46/0.38  0.43/0.34  0.48/0.38  0.50/0.42  0.49/0.39  0.50/0.43  0.50/0.40  0.51/0.38
multiclass: loss per window, frozen / updated
  0.66/0.66  0.63/0.62  0.70/0.70  0.69/0.62  0.65/0.62  0.70/0.66  0.70/0.60  0.62/0.56  0.73/0.62  0.65/0.56
```

The first window is predicted before any update, so both models give the same loss there. After a few windows
the updated model's loss is a third of the frozen one's for regression: the trees still split on the right
features, so moving the leaf values is enough.

## Choosing the strength

The mean loss of the last three windows, with three strengths:

| model | frozen | `lam` 0.1 | `lam` 1 | `lam` 10 |
|---|---|---|---|---|
| regression | 1.569 | 0.575 | 0.518 | 0.698 |
| binary | 0.500 | 0.451 | 0.405 | 0.454 |
| multiclass | 0.664 | 0.675 | 0.582 | 0.614 |

Too strong and the model lags behind; too weak and each window's noise moves it (for multiclass, `lam = 0.1` is
worse than no update at all). With a holdout, `fit(..., strategy="path")` chooses a strength for the first data,
which `update` then keeps; or pass the strength you want for the stream with `lam`, as here.

## Steps per update

`update(X, y, steps=1)` runs `steps` iterations of the optimizer of the last fit (Tree-Newton without one). With
`tree_newton` one iteration is a cycle over the trees with a Newton step for each; more steps move further
towards the window's minimum. Adam keeps its moment estimates in the model between windows (and in its pickle).

Next: [Fast inference](fast-inference.md).
