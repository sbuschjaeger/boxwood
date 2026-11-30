"""The leaf refit gives the results of the version with the strategies in C++ (git tag ``refit-v2``), recorded by
make_refit_reference.py in tests/reference/refit_v2.npz.

Bit for bit, except where a strategy runs several fits one after the other (the path): the C++ core then started
each run from the float64 parameters of the previous one, the Python strategy starts it from the stored float32
leaves. Those results agree to the float32 rounding of the leaves (relative 1e-6).
"""

import json
import math
import pathlib

import numpy as np
import pytest

import boxwood as bw

REF = np.load(pathlib.Path(__file__).resolve().parent / "reference" / "refit_v2.npz")
CASES = json.loads(str(REF["cases"]))
SCALARS = ["objective_start", "objective", "holdout_loss", "holdout_loss_start", "lambda"]
EXACT = ["iterations", "converged", "no_gain", "splits_used", "trees_removed"]


def data(task):
    return [REF[f"{task}/{name}"] for name in ["X", "y", "w", "Xh", "yh", "wh"]]


def ensemble(task, leaf_type="float32"):
    return bw.ObliviousTreeEnsemble.from_catboost_json(str(REF[f"{task}/json"]), leaf_type)


def is_exact(case):
    """Whether the case runs a single fit (bit for bit) or several in a row (to the rounding of the leaves)."""
    return CASES[case].get("strategy") != "path"


def check_close(actual, expected, exact, what):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape, what
    if exact:
        np.testing.assert_array_equal(actual, expected, err_msg=what)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, err_msg=what)


def check_model(case, ens, exact, prefix=None):
    prefix = prefix or case
    leaves = np.concatenate([lv.ravel() for lv in ens.leaves()]) if ens.info()["n_trees"] else np.empty(0)
    np.testing.assert_array_equal([len(s) for s in ens.splits()], REF[f"{case}/depth"], err_msg=case)
    check_close(leaves, REF[f"{prefix}/leaves"], exact, f"{prefix} leaves")
    check_close(ens.bias(), REF[f"{prefix}/bias"], exact, f"{prefix} bias")


def check_report(case, report, exact):
    expected = CASES[case]["report"]
    for key in EXACT:
        assert report[key] == expected[key], f"{case}: {key}"
    for key in SCALARS:
        check_close(report[key], expected[key], exact, f"{case}: {key}")
    assert len(report["path"]) == len(expected["path"]), case
    for got, want in zip(report["path"], expected["path"]):
        assert got["iterations"] == want["iterations"] and got["lambda"] == want["lambda"], case
        for key in ["objective", "holdout_loss"]:
            check_close(got[key], want[key], exact, f"{case}: path {key}")


def settings(case):
    c = CASES[case]
    return dict(strategy=c["strategy"], optimizer=c.get("optimizer", "tree_newton"), max_iter=40)


FITS = sorted(c for c in CASES if "budget" not in c and "max_bytes" not in c and "no_gain" not in c
              and "update" not in c)


@pytest.mark.parametrize("case", FITS)
def test_fit(case):
    task = case.split("/")[0]
    X, y, w, Xh, yh, wh = data(task)
    ens = ensemble(task, CASES[case]["leaf_type"])
    ens.fit(X, y, Xh, yh, sample_weight=w, holdout_weight=wh, **settings(case))
    check_report(case, ens.fit_report_, is_exact(case))
    check_model(case, ens, is_exact(case))


@pytest.mark.parametrize("case", sorted(c for c in CASES if "split_budget" in c or "max_bytes" in c))
def test_prune(case):
    task = case.split("/")[0]
    X, y, w, Xh, yh, wh = data(task)
    budget = dict(split_budget=CASES[case].get("split_budget"))
    if "max_bytes" in case:
        # The same budget for the trees: the rest of to_bytes() is smaller in format version 3 (no fit state).
        ens = ensemble(task)
        budget = dict(max_bytes=len(ens.to_bytes()) - ens.info()["tree_bytes"] + CASES[case]["tree_budget"])
    ens = ensemble(task).prune(X, y, Xh, yh, sample_weight=w, holdout_weight=wh, **budget, **settings(case))
    check_report(case, ens.prune_report_, is_exact(case))
    check_model(case, ens, is_exact(case))


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_no_gain(task):
    case = f"{task}/no_gain"
    X, y, w, Xh, yh, wh = data(task)
    ens = ensemble(task).fit(X, REF[f"{task}/noise"], Xh, yh, strategy="path", max_iter=40)
    check_report(case, ens.fit_report_, False)
    check_model(case, ens, CASES[case]["report"]["no_gain"])


@pytest.mark.parametrize("case", sorted(c for c in CASES if "update" in c))
def test_update(case):
    task = case.split("/")[0]
    X, y, w, Xh, yh, wh = data(task)
    ens = ensemble(task).fit(X, y, Xh, yh, sample_weight=w, holdout_weight=wh, **settings(case))
    check_report(case, ens.fit_report_, True)
    for i, want in enumerate(CASES[case]["updates"]):
        got = ens.update(Xh[i::2], yh[i::2], steps=3, sample_weight=wh[i::2]).update_report_
        assert got["steps"] == want["steps"]
        for key in ["objective_start", "objective"]:
            assert got[key] == want[key] or (math.isnan(got[key]) and math.isnan(want[key])), f"{case}: {key}"
    check_model(case, ens, True, prefix=f"{case}/after_update")
