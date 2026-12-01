#!/usr/bin/env python3
"""Refit the leaf values of the example models to drifted data.

Refinement keeps every split of the model and fits only the leaf values and the bias, all of them
together, to new data: no CatBoost, no new trees. For each task the script reports the evaluation
loss of the trained model and of the refits with each strategy, with Adam and with int8 leaves,
and the steps of the penalty path. It exits with an error if the path refit (float32 or int8) does
not beat the trained model, so it doubles as an end-to-end test. The docs include the sections
between the ``--8<--`` markers.

    python examples/03-refinement/fit.py
"""

import copy

from data import TASKS, load_model, load_new, loss


def fit_task(task: str) -> None:
    model = load_model(task)
    parts = load_new(task)
    X_fit, y_fit = parts["fit"]
    X_hold, y_hold = parts["holdout"]
    X_eval, y_eval = parts["eval"]
    losses = {"model": loss(task, model, X_eval, y_eval)}

    # --8<-- [start:path]
    refit = copy.deepcopy(model)  # fit changes the ensemble in place (and returns it)
    refit.fit(X_fit, y_fit, X_hold, y_hold, strategy="path")
    report = refit.fit_report_
    # --8<-- [end:path]
    losses["path"] = loss(task, refit, X_eval, y_eval)

    # --8<-- [start:strategies]
    fixed = copy.deepcopy(model).fit(X_fit, y_fit, strategy="fixed", lam=1.0)  # no holdout needed
    early = copy.deepcopy(model).fit(X_fit, y_fit, X_hold, y_hold, strategy="early_stop")
    adam = copy.deepcopy(model).fit(X_fit, y_fit, X_hold, y_hold, strategy="path", optimizer="adam")
    # --8<-- [end:strategies]
    losses["fixed"] = loss(task, fixed, X_eval, y_eval)
    losses["early_stop"] = loss(task, early, X_eval, y_eval)
    losses["adam"] = loss(task, adam, X_eval, y_eval)

    # --8<-- [start:int8]
    q8 = load_model(task, leaf_type="int8")  # from_catboost_json(text, leaf_type="int8")
    q8.fit(X_fit, y_fit, X_hold, y_hold, strategy="path")  # fits in float64, stores int8
    # --8<-- [end:int8]
    losses["int8"] = loss(task, q8, X_eval, y_eval)

    print(f"{task:<10} " + "  ".join(f"{name} {value:.4f}" for name, value in losses.items()))
    # --8<-- [start:report]
    print(f"  lambda {report['lambda']:g}, no_gain {report['no_gain']}; the path:")
    for step in report["path"]:
        print(f"    lambda {step['lambda']:<7g} holdout loss {step['holdout_loss']:.4f}  {step['iterations']} steps")
    # --8<-- [end:report]
    print(f"  early_stop no_gain {early.fit_report_['no_gain']}")
    # The path and its int8 twin must beat the trained model. The other runs are reported: with a holdout, a
    # run that does not improve on it keeps the model as it was (no_gain), and fixed has no holdout at all.
    for name in ("path", "int8"):
        assert losses[name] < losses["model"], f"{task}: {name} did not improve on the trained model"


def main() -> None:
    print("evaluation loss on the drifted data (RMSE for regression, log loss for the classifiers)")
    for task in TASKS:
        fit_task(task)
    print("all checks passed")


if __name__ == "__main__":
    main()
