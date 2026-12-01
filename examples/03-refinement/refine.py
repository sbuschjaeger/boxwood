"""Adapt a CatBoost model to new data with boxwood, without retraining.

The models of examples/models were trained on train.csv. In new.csv the relation between the
features and the target has changed (x0 counts more, the effect of the city is reversed), so the
trained model predicts it badly. Refinement keeps every split of the trees and fits only the leaf
values and the bias to the new data. This script shows the three ways to do it:

- fit():    refit all leaves to a batch of new data,
- prune():  make the model smaller (fewer splits) and refit it,
- update(): adapt the model online, one small window of data at a time.

It uses the regression model and reports the root mean squared error (RMSE); change TASK to
"binary" or "multiclass" for the classifiers (the loss is then the log loss).

    python examples/03-refinement/refine.py
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

import boxwood as bw

TASK = "regression"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / TASK


def loss(model, X, y):
    """The RMSE for regression, the mean log loss for the classifiers."""
    p = model.predict(X)
    if TASK == "regression":
        return np.sqrt(np.mean((p[:, 0] - y) ** 2))
    if TASK == "binary":  # p is the probability of class 1
        p_true = np.where(y == 1, p[:, 0], 1 - p[:, 0])
    else:  # one probability per class
        p_true = p[np.arange(len(y)), y.astype(int)]
    return -np.mean(np.log(np.clip(p_true, 1e-12, None)))


# 1. Load the model and the new data.
# The 1,500 new observations are split in three: 750 to fit on, 375 as a holdout that fit() uses to
# choose how far to move away from the trained model, and 375 to evaluate the result on.
model = bw.ObliviousTreeEnsemble.from_catboost_json((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
new = pd.read_csv(MODEL_DIR / "new.csv", dtype={"color": str, "city": str})
X, y = new.drop(columns="y"), new["y"].to_numpy()
X_fit, y_fit = X[:750], y[:750]
X_hold, y_hold = X[750:1125], y[750:1125]
X_eval, y_eval = X[1125:], y[1125:]
print(f"1. the trained model on the new data: loss {loss(model, X_eval, y_eval):.3f}")

# 2. Refit the leaves.
# fit() minimizes the loss on the fit data plus a penalty lam * (distance to the trained leaves).
# With strategy="path" it tries a sequence of penalties, from large to small, and keeps the one with
# the lowest loss on the holdout. fit() changes the model in place, so we refit a copy.
refit = copy.deepcopy(model)
refit.fit(X_fit, y_fit, X_hold, y_hold, strategy="path")
print(f"2. refit: loss {loss(refit, X_eval, y_eval):.3f} (penalty chosen on the holdout: "
      f"{refit.fit_report_['lambda']:g})")

# 3. Prune.
# The cost of a prediction is the number of splits it evaluates: the sum of the tree depths.
# prune() cuts the deepest levels until the model fits a budget of splits, then refits the leaves
# like fit(). Here: half of the splits.
budget = model.info()["n_splits"] // 2
pruned = copy.deepcopy(model)
pruned.prune(X_fit, y_fit, X_hold, y_hold, split_budget=budget)
print(f"3. pruned to {pruned.info()['n_splits']} of {model.info()['n_splits']} splits: "
      f"loss {loss(pruned, X_eval, y_eval):.3f}, {len(pruned.to_bytes()) // 1024} KiB "
      f"instead of {len(model.to_bytes()) // 1024} KiB")

# 4. Update online.
# When data arrives as a stream, update() adapts the model to each new window with a few cheap steps
# that stay close to the current leaves. Each window is predicted first (the error a user sees) and
# learned afterwards. The frozen model, never updated, is the comparison.
live = copy.deepcopy(model)
print("4. online, windows of 150 observations: loss of the frozen / the updated model")
for start in range(0, len(y), 150):
    X_window, y_window = X[start:start + 150], y[start:start + 150]
    print(f"   window {start // 150 + 1:>2}: {loss(model, X_window, y_window):.3f} / {loss(live, X_window, y_window):.3f}")
    live.update(X_window, y_window, steps=3, lam=1.0)
