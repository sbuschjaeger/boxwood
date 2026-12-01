"""The leaf refit gives the results of the version with the strategies in C++ (git tag ``refit-v2``), recorded by
make_refit_reference.py in tests/reference/refit_v2.npz.

Every single fit (fixed, early_stop, update, and the cut of prune) gives the same bits. The path is different by
design: it used to warm-start each lambda from the previous solution; now every lambda is an independent fit from
the start. So for the path the test checks that its result is, bit for bit, the fixed fit with the chosen lambda.

The reference was recorded on Linux. The fit of the binary and multiclass losses calls exp, log and log1p, which
come from the system's math library; macOS and Windows round some of their results differently in the last bit.
So the same bits are required only on Linux, without BOXWOOD_FMA. Elsewhere, and in a build that fuses
multiply-adds (bw.bit_exact() is false), the leaves, the bias and the losses only have to be within 1e-6 relative.
"""

import json
import pathlib
import sys

import numpy as np
import pytest

import boxwood as bw

REF = np.load(pathlib.Path(__file__).resolve().parent / "reference" / "refit_v2.npz")
CASES = json.loads(str(REF["cases"]))
SCALARS = ["objective_start", "objective", "holdout_loss", "holdout_loss_start", "lambda"]
EXACT = ["iterations", "converged", "no_gain", "splits_used", "trees_removed"]


SAME_BITS = sys.platform == "linux" and bw.bit_exact()


def assert_same(got, want, err_msg=""):
    """Bit for bit on Linux without fusing; elsewhere |got - want| <= 1e-6 * max(1, |want|)."""
    if SAME_BITS:
        np.testing.assert_array_equal(got, want, err_msg=err_msg)
        return
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{err_msg}: NaN in one of the two"
    error = np.max(np.abs(np.nan_to_num(got) - np.nan_to_num(want)) / np.maximum(1.0, np.abs(np.nan_to_num(want))),
                   initial=0.0)
    assert error <= 1e-6, f"{err_msg}: largest relative difference {error:.1e}"


def data(task):
    return [REF[f"{task}/{name}"] for name in ["X", "y", "w", "Xh", "yh", "wh"]]


def ensemble(task, leaf_type="float32"):
    return bw.ObliviousTreeEnsemble.from_catboost_json(str(REF[f"{task}/json"]), leaf_type)


def is_path(case):
    return CASES[case].get("strategy") == "path"


def leaves(ens):
    return np.concatenate([lv.ravel() for lv in ens.leaves()]) if ens.info()["n_trees"] else np.empty(0)


def check_model(case, ens, prefix=None):
    prefix = prefix or case
    np.testing.assert_array_equal([len(s) for s in ens.splits()], REF[f"{case}/depth"], err_msg=case)
    assert_same(leaves(ens), REF[f"{prefix}/leaves"], err_msg=f"{prefix} leaves")
    assert_same(ens.bias(), REF[f"{prefix}/bias"], err_msg=f"{prefix} bias")


def check_report(case, report):
    expected = CASES[case]["report"]
    for key in EXACT:
        assert report[key] == expected[key], f"{case}: {key}"
    for key in SCALARS:
        assert_same(report[key], expected[key], err_msg=f"{case}: {key}")


def check_path(ens, start, train, hold, **settings):
    """The path's result is the fixed fit with its lambda (or, with no gain, the start), bit for bit."""
    report = ens.fit_report_
    assert len(report["path"]) >= 1
    if report["no_gain"]:
        assert ens.to_bytes() == start.to_bytes()
        return
    holds = [step["holdout_loss"] for step in report["path"]]
    assert report["holdout_loss"] == min(holds) < report["holdout_loss_start"]
    fixed = start.fit(*train, *hold, strategy="fixed", lam=report["lambda"], **settings)
    assert fixed.to_bytes() == ens.to_bytes()
    assert fixed.fit_report_["holdout_loss"] == report["holdout_loss"]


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
    if is_path(case):
        s = {k: v for k, v in settings(case).items() if k != "strategy"}
        check_path(ens, ensemble(task, CASES[case]["leaf_type"]), (X, y), (Xh, yh), sample_weight=w,
                   holdout_weight=wh, **s)
        return
    check_report(case, ens.fit_report_)
    check_model(case, ens)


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
    if is_path(case):  # the cut is the same; the fits after it follow the new path
        np.testing.assert_array_equal([len(s) for s in ens.splits()], REF[f"{case}/depth"], err_msg=case)
        assert ens.prune_report_["trees_removed"] == CASES[case]["report"]["trees_removed"]
        return
    check_report(case, ens.prune_report_)
    check_model(case, ens)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_no_gain(task):
    case = f"{task}/no_gain"
    X, y, w, Xh, yh, wh = data(task)
    ens = ensemble(task).fit(X, REF[f"{task}/noise"], Xh, yh, strategy="path", max_iter=40)
    check_path(ens, ensemble(task), (X, REF[f"{task}/noise"]), (Xh, yh), max_iter=40)


@pytest.mark.parametrize("case", sorted(c for c in CASES if "update" in c))
def test_update(case):
    task = case.split("/")[0]
    X, y, w, Xh, yh, wh = data(task)
    ens = ensemble(task).fit(X, y, Xh, yh, sample_weight=w, holdout_weight=wh, **settings(case))
    check_report(case, ens.fit_report_)
    for i, want in enumerate(CASES[case]["updates"]):
        got = ens.update(Xh[i::2], yh[i::2], steps=3, sample_weight=wh[i::2]).update_report_
        assert got["steps"] == want["steps"]
        for key in ["objective_start", "objective"]:
            assert_same(got[key], want[key], err_msg=f"{case}: {key}")
    check_model(case, ens, prefix=f"{case}/after_update")
