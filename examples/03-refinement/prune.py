#!/usr/bin/env python3
"""Prune the example models to split budgets and refit them to drifted data.

The cost of a prediction is the number of split evaluations per observation, the sum of the tree
depths. ``prune`` cuts every tree to its first levels so the ensemble fits a budget (a tree cut to no
level goes into the bias), then refits the leaves as ``fit`` does. For each task the script prunes
to all, a half, a quarter and an eighth of the splits and reports the trees kept, the bytes and the
evaluation loss. It exits with an error if a model exceeds its budget or the half budget does not
beat the trained model. The docs include the sections between the ``--8<--`` markers.

    python examples/03-refinement/prune.py
"""

import copy

from data import TASKS, load_model, load_new, loss


def prune_task(task: str) -> None:
    model = load_model(task)
    parts = load_new(task)
    X_fit, y_fit = parts["fit"]
    X_hold, y_hold = parts["holdout"]
    X_eval, y_eval = parts["eval"]
    n_splits = model.info()["n_splits"]
    print(f"{task}: the trained model has {model.info()['n_trees']} trees, {n_splits} splits, "
          f"evaluation loss {loss(task, model, X_eval, y_eval):.4f}")

    for fraction in (1, 2, 4, 8):
        budget = n_splits // fraction
        # --8<-- [start:prune]
        pruned = copy.deepcopy(model)
        pruned.prune(X_fit, y_fit, X_hold, y_hold, split_budget=budget)  # or max_bytes=...
        report = pruned.prune_report_  # the report of fit, with trees_removed
        # --8<-- [end:prune]
        info = pruned.info()
        assert report["splits_used"] == info["n_splits"] <= budget
        value = loss(task, pruned, X_eval, y_eval)
        print(f"  budget {budget:>3}: {info['n_trees']:>3} trees ({report['trees_removed']:>2} removed), "
              f"{len(pruned.to_bytes()):>5} bytes, evaluation loss {value:.4f}")
        if fraction == 2:
            assert value < loss(task, model, X_eval, y_eval), f"{task}: the half budget did not beat the model"


def main() -> None:
    for task in TASKS:
        prune_task(task)
    print("all checks passed")


if __name__ == "__main__":
    main()
