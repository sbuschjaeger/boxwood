#!/usr/bin/env python3
"""Refine the example models to new data: refit the leaves, prune, update online, quantize.

The models were trained on ``train.csv``; ``new.csv`` comes from the same features after the target
changed (x0 counts more, the city effects reversed). Refinement keeps every split of the model and
changes only the leaf values and the bias, so it needs no CatBoost and takes a fraction of a
retraining. ``new.csv`` is cut into three parts: the first 750 observations to fit on, the next 375
as the holdout that chooses the penalty, the last 375 to evaluate on.

For each task the script reports the evaluation loss of

- ``model``: the model as trained;
- ``fit``: the leaves refit on the new data (``fit``, choosing the penalty on the holdout);
- ``prune``: the trees cut to half the split evaluations, then refit (``prune``);
- ``update``: the leaves adapted batch by batch, as data that arrives over time (``update``);
- ``int8``: the refit with int8 leaves (a half to a third of the bytes of float32).

It exits with an error if refitting does not beat the trained model, so it doubles as an
end-to-end test.

    python examples/03-refinement/refine.py
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

import boxwood as bw

MODELS = Path(__file__).resolve().parents[1] / "models"
TASKS = ("regression", "binary", "multiclass")


def loss(task: str, ens: bw.ObliviousTreeEnsemble, X: pd.DataFrame, y: np.ndarray) -> float:
    """The loss of the task: RMSE for regression, the mean log loss for the classifiers."""
    p = ens.predict(X)
    if task == "regression":
        return float(np.sqrt(np.mean((p[:, 0] - y) ** 2)))
    if task == "binary":
        p = np.clip(p[:, 0], 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y.astype(int)], 1e-12, None))))


def refine_task(task: str) -> None:
    text = (MODELS / task / "model.json").read_text(encoding="utf-8")
    model = bw.ObliviousTreeEnsemble.from_catboost_json(text)
    new = pd.read_csv(MODELS / task / "new.csv", dtype={"color": str, "city": str})
    X, y = new.drop(columns="y"), new["y"].to_numpy()
    fit_part, hold_part, eval_part = slice(0, 750), slice(750, 1125), slice(1125, None)
    X_fit, y_fit, X_hold, y_hold = X[fit_part], y[fit_part], X[hold_part], y[hold_part]
    X_eval, y_eval = X[eval_part], y[eval_part]
    losses = {"model": loss(task, model, X_eval, y_eval)}

    # Refit every leaf value; the "path" strategy tries penalties from strong to weak and keeps the
    # one with the lowest holdout loss.
    refit = copy.deepcopy(model).fit(X_fit, y_fit, X_hold, y_hold, strategy="path")
    losses["fit"] = loss(task, refit, X_eval, y_eval)

    # Cut the trees to half the split evaluations per observation, then refit the cut ensemble.
    budget = model.info()["n_splits"] // 2
    pruned = copy.deepcopy(model).prune(X_fit, y_fit, X_hold, y_hold, split_budget=budget)
    assert pruned.info()["n_splits"] <= budget
    losses["prune"] = loss(task, pruned, X_eval, y_eval)

    # Data that arrives over time: one update per batch of 150 observations (the fit and holdout
    # parts), each three Tree-Newton steps anchored at the leaves before it. The penalty keeps a small
    # batch from moving the leaves too far; 0.1 or 0.3 already overfit a batch here.
    online = copy.deepcopy(model)
    for start in range(0, 1125, 150):
        online.update(X[start:start + 150], y[start:start + 150], steps=3, lam=1.0)
    losses["update"] = loss(task, online, X_eval, y_eval)

    # The same refit with int8 leaves.
    q8 = bw.ObliviousTreeEnsemble.from_catboost_json(text, leaf_type="int8")
    q8.fit(X_fit, y_fit, X_hold, y_hold, strategy="path")
    losses["int8"] = loss(task, q8, X_eval, y_eval)

    print(f"{task:<10} " + "  ".join(f"{name} {value:.4f}" for name, value in losses.items()) +
          f"  (penalty {refit.fit_report_['lambda']:g}, {model.info()['n_splits']} -> "
          f"{pruned.info()['n_splits']} splits, {len(model.to_bytes()) // 1024} -> {len(q8.to_bytes()) // 1024} KiB)")
    for name in ("fit", "prune", "update", "int8"):
        assert losses[name] < losses["model"], f"{task}: {name} did not improve on the trained model"


def main() -> None:
    print("evaluation loss on new data (RMSE for regression, log loss for the classifiers; lower is better)")
    for task in TASKS:
        refine_task(task)
    print("all checks passed")


if __name__ == "__main__":
    main()
