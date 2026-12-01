#!/usr/bin/env python3
"""Generate the data and train the three CatBoost models that all examples share.

Writes one directory per task (regression, binary, multiclass) under ``examples/models/`` (or ``--out``):

- ``train.csv``: the 2,000 observations the model was trained on.
- ``new.csv``: 1,500 observations from the same features after a drift of the target: the data
  the refinement example (03) refits the leaves to.
- ``test.csv``: 200 observations of the training distribution and a few edge cases (missing and
  infinite values, a value exactly at a border, categories the model has never seen).
- ``model.json``: the CatBoost model (``save_model(format="json")``).
- ``expected.csv``: boxwood's margins of ``test.csv``, the reference every serving example compares
  with bit for bit.

Every file is text. The features are float32 and written with nine significant digits, the margins
are float64 with seventeen, so both read back as exactly the same bits. Training runs on one thread
with a fixed seed, so a run with the same CatBoost and numpy versions writes the same files.

    python examples/00-prerequisites/train_models.py              # rewrite examples/models
    python examples/00-prerequisites/train_models.py --out /tmp/m # write elsewhere
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoost, Pool

import boxwood as bw

MODELS = Path(__file__).resolve().parents[1] / "models"
TASKS = ("regression", "binary", "multiclass")
NUMERIC = [f"x{j}" for j in range(6)]
CATEGORICAL = ["color", "city"]
COLORS = ["red", "green", "blue", "grey"]  # 4 values: CatBoost one-hot encodes them
CITIES = [f"city_{j:02d}" for j in range(12)]  # 12 values: CatBoost uses CTR statistics
N_TRAIN, N_NEW, N_TEST = 2000, 1500, 200
# --8<-- [start:params]
PARAMS = {
    "iterations": 100,
    "depth": 5,
    "learning_rate": 0.15,
    "one_hot_max_size": 4,
    "max_ctr_complexity": 2,  # also CTRs of the combination color x city
    "thread_count": 1,  # deterministic
    "random_seed": 0,
    "allow_writing_files": False,
    "verbose": False,
}
LOSS = {"regression": "RMSE", "binary": "Logloss", "multiclass": "MultiClass"}
# --8<-- [end:params]


def make_features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Six numeric features (float32, 5% missing in x5) and two categorical ones.

    Args:
        rng: The random generator.
        n: The number of observations.

    Returns:
        A frame with the columns ``x0..x5, color, city``.
    """
    x = rng.standard_normal((n, len(NUMERIC))).astype(np.float32)
    x[rng.random(n) < 0.05, 5] = np.nan
    frame = pd.DataFrame(x, columns=NUMERIC)
    frame["color"] = rng.choice(COLORS, size=n)
    frame["city"] = rng.choice(CITIES, size=n)
    return frame


def scores(frame: pd.DataFrame, drift: bool) -> np.ndarray:
    """The noise-free scores behind the targets, three per observation.

    Score 0 drives regression and binary; multiclass takes the most likely of all three. With
    ``drift`` the weight of x0 grows and the city effects reverse, as after a change in the world
    the model was trained on.

    Args:
        frame: The features.
        drift: Whether to use the drifted relationship.

    Returns:
        A float64 array of shape ``(n, 3)``.
    """
    x = frame[NUMERIC].to_numpy(dtype=np.float64)
    color = frame["color"].map(dict(zip(COLORS, (0.5, -0.5, 0.0, 1.0)))).to_numpy()
    city_effect = np.linspace(-1.0, 1.0, len(CITIES))
    city = frame["city"].map(dict(zip(CITIES, -city_effect if drift else city_effect))).to_numpy()
    x5 = np.nan_to_num(x[:, 5], nan=-1.0)
    s0 = (2.5 if drift else 1.5) * x[:, 0] + np.sin(2 * x[:, 1]) + x[:, 2] * x[:, 3] + color + city + 0.3 * (x5 > 0)
    s1 = 2.0 * x[:, 1] - x[:, 0] + 0.5 * x[:, 4] ** 2 - color
    return np.column_stack([s0, s1, np.zeros(len(x))])


def targets(task: str, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw the target of `task` from the scores.

    Args:
        task: ``"regression"``, ``"binary"`` or ``"multiclass"``.
        s: The scores of :func:`scores`.
        rng: The random generator.

    Returns:
        A float64 target (regression), 0/1 labels (binary) or class labels 0..2 (multiclass).
    """
    if task == "regression":
        return s[:, 0] + 0.3 * rng.standard_normal(len(s))
    if task == "binary":
        return (rng.random(len(s)) < 1 / (1 + np.exp(-s[:, 0]))).astype(np.int64)
    return np.argmax(s + rng.gumbel(size=s.shape), axis=1).astype(np.int64)


def edge_rows(frame: pd.DataFrame, model_json: str) -> pd.DataFrame:
    """Observations at the edges of the input encoding: missing, infinite, at a border, unseen.

    Args:
        frame: A few ordinary observations to modify.
        model_json: The CatBoost model, for one of its borders.

    Returns:
        Six observations.
    """
    import json  # noqa: PLC0415

    border = json.loads(model_json)["features_info"]["float_features"][0]["borders"][0]
    edges = frame.iloc[:6].copy().reset_index(drop=True)
    edges.loc[0, "x0"] = np.nan
    edges.loc[1, "x1"] = np.inf
    edges.loc[2, "x2"] = -np.inf
    edges.loc[3, "x0"] = np.float32(border)  # exactly at a border: CatBoost goes to the lower side
    edges.loc[4, "color"] = "purple"  # never seen in training
    edges.loc[5, "city"] = "city_99"
    return edges


def train(task: str, train_frame: pd.DataFrame) -> str:
    """Train the model of `task` and return its JSON export.

    Args:
        task: The task.
        train_frame: The training features and the target ``y``.

    Returns:
        The text of ``save_model(format="json")``.
    """
    # --8<-- [start:train]
    pool = Pool(train_frame[NUMERIC + CATEGORICAL], label=train_frame["y"], cat_features=CATEGORICAL)
    model = CatBoost({**PARAMS, "loss_function": LOSS[task]})  # RMSE, Logloss or MultiClass
    model.fit(pool)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        model.save_model(str(path), format="json", pool=pool)  # the pool adds the category hash table
        return path.read_text(encoding="utf-8")
    # --8<-- [end:train]


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write `frame` with the float32 features at nine significant digits (exact round trip)."""
    frame.to_csv(path, index=False, float_format="%.9g", lineterminator="\n")


def write_expected(model_json: str, test: pd.DataFrame, path: Path) -> None:
    """Write boxwood's margins of `test` (float64, seventeen significant digits: exact round trip)."""
    ens = bw.ObliviousTreeEnsemble.from_catboost_json(model_json)
    ens.set_backend("scalar")  # every backend gives the same bits; scalar is the reference
    margin = ens.predict_margin(test[NUMERIC + CATEGORICAL])
    columns = [f"margin_{k}" for k in range(margin.shape[1])]
    pd.DataFrame(margin, columns=columns).to_csv(path, index=False, float_format="%.17g", lineterminator="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=MODELS, help="output directory (default: examples/models)")
    args = parser.parse_args()

    for seed, task in enumerate(TASKS):
        rng = np.random.default_rng(seed)
        frames = {}
        for name, n, drift in (("train", N_TRAIN, False), ("new", N_NEW, True), ("test", N_TEST, False)):
            frame = make_features(rng, n)
            frame["y"] = targets(task, scores(frame, drift), rng)
            frames[name] = frame
        model_json = train(task, frames["train"])
        frames["test"] = pd.concat([frames["test"], edge_rows(frames["test"], model_json)], ignore_index=True)

        out = args.out / task
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.json").write_text(model_json, encoding="utf-8")
        for name, frame in frames.items():
            write_csv(frame, out / f"{name}.csv")
        write_expected(model_json, frames["test"], out / "expected.csv")
        print(f"{task}: {out}/ (model.json {len(model_json) // 1024} KiB, " +
              ", ".join(f"{name}.csv {len(f)} rows" for name, f in frames.items()) + ")")


if __name__ == "__main__":
    main()
