"""The data of the refinement examples: the drifted observations of new.csv, cut in three, and the loss.

The models were trained on ``train.csv``; ``new.csv`` has the same features after the target changed
(x0 counts more, the city effects reversed). Its first 750 observations are the data to refit on,
the next 375 the holdout that chooses the penalty, the last 375 the evaluation data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import boxwood as bw

MODELS = Path(__file__).resolve().parents[1] / "models"
TASKS = ("regression", "binary", "multiclass")


def load_model(task: str, leaf_type: str = "float32") -> bw.ObliviousTreeEnsemble:
    """The model of `task` as trained."""
    text = (MODELS / task / "model.json").read_text(encoding="utf-8")
    return bw.ObliviousTreeEnsemble.from_catboost_json(text, leaf_type=leaf_type)


def load_new(task: str) -> "dict[str, tuple[pd.DataFrame, np.ndarray]]":
    """The drifted observations as ``{"fit": (X, y), "holdout": (X, y), "eval": (X, y), "all": (X, y)}``."""
    new = pd.read_csv(MODELS / task / "new.csv", dtype={"color": str, "city": str})
    X, y = new.drop(columns="y"), new["y"].to_numpy()
    parts = {"fit": slice(0, 750), "holdout": slice(750, 1125), "eval": slice(1125, None), "all": slice(None)}
    return {name: (X[part], y[part]) for name, part in parts.items()}


def loss(task: str, ens: bw.ObliviousTreeEnsemble, X: pd.DataFrame, y: np.ndarray) -> float:
    """The loss of the task: RMSE for regression, the mean log loss for the classifiers."""
    p = ens.predict(X)
    if task == "regression":
        return float(np.sqrt(np.mean((p[:, 0] - y) ** 2)))
    if task == "binary":
        p = np.clip(p[:, 0], 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y.astype(int)], 1e-12, None))))
