"""Write tests/reference/refit_v2.npz: the results of the leaf refit of boxwood 0.x with the fit in C++ (git tag
``refit-v2``), which test_refit_reference.py compares the current code with.

Runs only against that version (it uses its API: ``ObliviousTreeEnsemble.fit`` with strategies and budgets and
``ObliviousTreeEnsemble.update``). The file holds everything a case needs, so the test does not depend on CatBoost or
numpy's random streams: the CatBoost JSON of every model, the data, and per case the leaves, the bias and the
report.

    python tests/make_refit_reference.py   # with build/release/python of the tagged version on the path
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conftest  # noqa: E402  (puts the built package on the path)
import boxwood as bw  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "reference" / "refit_v2.npz"

N_TRAIN, N_HOLD, N_FEATURES = 400, 200, 5
TASKS = {"regression": "RMSE", "binary": "Logloss", "multiclass": "MultiClass"}
STRATEGIES = ["fixed", "path", "early_stop"]
OPTIMIZERS = ["tree_newton", "adam", "gradient_descent"]


def make_data(task, rng):
    """Features and targets of one task: train and holdout."""
    X = rng.standard_normal((N_TRAIN + N_HOLD, N_FEATURES)).astype(np.float32)
    z = X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + 0.3 * rng.standard_normal(len(X))
    if task == "regression":
        y = 100.0 + 20.0 * z  # mean and scale far from 0 and 1: sigma matters
    elif task == "binary":
        y = (z > 0).astype(np.float64)
    else:
        y = np.digitize(z, [-0.5, 0.5]).astype(np.float64)
    w = rng.uniform(0.5, 2.0, len(X))
    return X[:N_TRAIN], y[:N_TRAIN], w[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:], w[N_TRAIN:]


def result(ote, report):
    """The leaves (all trees, concatenated), the depths, the bias and the report of one case."""
    leaves = np.concatenate([lv.ravel() for lv in ote.leaves()]) if ote.info()["n_trees"] else np.empty(0)
    depth = np.array([len(s) for s in ote.splits()], dtype=np.int64)
    return leaves, depth, ote.bias(), report


def main():
    rng = np.random.default_rng(20261130)
    arrays, cases = {}, {}
    for task, loss in TASKS.items():
        X, y, w, Xh, yh, wh = make_data(task, rng)
        model = conftest.train_catboost(X, y, loss_function=loss, iterations=30, depth=4)
        text = conftest.catboost_json(model)
        arrays[f"{task}/json"] = np.array(text)
        for name, a in zip(["X", "y", "w", "Xh", "yh", "wh"], [X, y, w, Xh, yh, wh]):
            arrays[f"{task}/{name}"] = a

        def run(case, leaf_type="float32", **kw):
            ote = bw.ObliviousTreeEnsemble.from_catboost_json(text, leaf_type)
            rep = ote.fit(X, y, Xh, yh, sample_weight=w, holdout_weight=wh, max_iter=40, **kw)
            out = result(ote, rep)
            cases[f"{task}/{case}"] = dict(kw, leaf_type=leaf_type, report=out[3])
            arrays[f"{task}/{case}/leaves"], arrays[f"{task}/{case}/depth"], arrays[f"{task}/{case}/bias"] = out[:3]
            return ote

        for strategy in STRATEGIES:
            for optimizer in OPTIMIZERS:
                run(f"{strategy}-{optimizer}", strategy=strategy, optimizer=optimizer)
        run("path-tree_newton-int8", leaf_type="int8", strategy="path", optimizer="tree_newton")
        for strategy in ["fixed", "path"]:
            run(f"{strategy}-split_budget", strategy=strategy, split_budget=20)
            # The byte budget of the trees: max_bytes minus the rest of to_bytes() in this version's format.
            ote = bw.ObliviousTreeEnsemble.from_catboost_json(text)
            rest = len(ote.to_bytes()) - ote.info()["tree_bytes"]
            run(f"{strategy}-max_bytes", strategy=strategy, max_bytes=rest + 600)
            cases[f"{task}/{strategy}-max_bytes"]["tree_budget"] = 600
        # A target unrelated to the features: no run beats the start on the holdout.
        noise = rng.permutation(y)
        ote = bw.ObliviousTreeEnsemble.from_catboost_json(text)
        rep = ote.fit(X, noise, Xh, yh, strategy="path", max_iter=40)
        cases[f"{task}/no_gain"] = dict(strategy="path", target="noise", report=rep)
        arrays[f"{task}/noise"] = noise
        out = result(ote, rep)
        arrays[f"{task}/no_gain/leaves"], arrays[f"{task}/no_gain/depth"], arrays[f"{task}/no_gain/bias"] = out[:3]
        # update after a fit: steps on two new windows (the holdout halves), continuing Adam's state.
        for optimizer in ["tree_newton", "adam"]:
            ote = run(f"update-{optimizer}", strategy="fixed", optimizer=optimizer)
            reps = [ote.update(Xh[i::2], yh[i::2], steps=3, sample_weight=wh[i::2]) for i in range(2)]
            case = f"update-{optimizer}"
            cases[f"{task}/{case}"]["updates"] = reps
            out = result(ote, None)
            arrays[f"{task}/{case}/after_update/leaves"], _, arrays[f"{task}/{case}/after_update/bias"] = out[:3]

    arrays["cases"] = np.array(json.dumps(cases, sort_keys=True))
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **arrays)
    print(f"{OUT}: {len(cases)} cases, {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
