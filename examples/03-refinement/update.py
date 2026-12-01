#!/usr/bin/env python3
"""Update the example models online, window by window of the drifted data.

``new.csv`` arrives as a stream of ten windows of 150 observations. Each window is first predicted,
which is the error a user sees, and then used to ``update`` the model: three Tree-Newton steps on
the window, anchored at the leaves before it. A frozen copy of the trained model shows what happens
without updates. The script also compares penalties, and exits with an error if the updated model
does not beat the frozen one on the last three windows. The docs include the sections between the
``--8<--`` markers.

    python examples/03-refinement/update.py
"""

import copy

import numpy as np

from data import TASKS, load_model, load_new, loss

WINDOW = 150


def stream(task: str, lam: float) -> "tuple[list[float], list[float]]":
    """The loss of the frozen and of the updated model on each window, before the window's update."""
    # --8<-- [start:stream]
    frozen = load_model(task)
    live = copy.deepcopy(frozen)
    X, y = load_new(task)["all"]
    frozen_losses, live_losses = [], []
    for start in range(0, len(y), WINDOW):
        X_window, y_window = X[start:start + WINDOW], y[start:start + WINDOW]
        frozen_losses.append(loss(task, frozen, X_window, y_window))
        live_losses.append(loss(task, live, X_window, y_window))  # predicted before it learns the window
        live.update(X_window, y_window, steps=3, lam=lam)
    # --8<-- [end:stream]
    return frozen_losses, live_losses


def main() -> None:
    for task in TASKS:
        frozen, live = stream(task, lam=1.0)
        print(f"{task}: loss per window, frozen / updated")
        print("  " + "  ".join(f"{f:.2f}/{u:.2f}" for f, u in zip(frozen, live)))
        last = {lam: float(np.mean(stream(task, lam)[1][-3:])) for lam in (0.1, 1.0, 10.0)}
        print(f"  last three windows: frozen {np.mean(frozen[-3:]):.3f}, updated with lam " +
              ", ".join(f"{lam:g}: {value:.3f}" for lam, value in last.items()))
        assert last[1.0] < np.mean(frozen[-3:]), f"{task}: the updates did not beat the frozen model"
    print("all checks passed")


if __name__ == "__main__":
    main()
