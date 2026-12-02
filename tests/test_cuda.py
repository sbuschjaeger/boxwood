"""The CUDA backend: prediction gives the bits of the CPU backends, a fit on the device gives the results of the
CPU fit within 1e-6 relative and the same bits on every run.

The other tests that loop over bw.backends() run the CUDA backend too. These tests add batches larger than one
device chunk and the fits; they are skipped without a CUDA device (or a build without BOXWOOD_CUDA).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from catboost import CatBoostRegressor

import boxwood as bw
import test_refit_reference as ref

pytestmark = pytest.mark.skipif("cuda" not in bw.backends(), reason="needs the CUDA backend and a CUDA device")


def relative(got, want):
    """The largest |got - want| / max(1, |want|)."""
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    return float(np.max(np.abs(got - want) / np.maximum(1.0, np.abs(want)), initial=0.0))


def test_cuda_is_never_the_default():
    assert bw.backends()[0] != "cuda"


def test_batches_larger_than_a_device_chunk():
    """1.1 million observations are two chunks of the device call (at most 2^20 each); also int8 leaves and
    leaf_index."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1_100_000, 5)).astype(np.float32)
    X[::97, 1] = np.nan
    y = X[:, 0] + np.sin(X[:, 2]) + rng.normal(scale=0.1, size=len(X))
    cb = CatBoostRegressor(iterations=40, depth=6, verbose=0, random_seed=0, thread_count=1).fit(X[:2000], y[:2000])
    for leaf_type in ("float32", "int8"):
        ens = bw.ObliviousTreeEnsemble.from_catboost(cb, leaf_type=leaf_type)
        ens.set_backend("scalar")
        margin, leaves = ens.predict_margin(X), ens.leaf_index(X)
        ens.set_backend("cuda")
        np.testing.assert_array_equal(ens.predict_margin(X), margin)
        np.testing.assert_array_equal(ens.leaf_index(X), leaves)
        np.testing.assert_array_equal(ens.predict_margin(X[:1]), margin[:1])


def fit_both(case, fit):
    """fit(ensemble) on the CPU and twice on the device; returns the three ensembles."""
    out = []
    for backend in ("", "cuda", "cuda"):
        ens = ref.ensemble(case.split("/")[0], ref.CASES[case].get("leaf_type", "float32"))
        ens.set_backend(backend)
        out.append(fit(ens))
    return out


@pytest.mark.parametrize("case", [c for c in ref.FITS if not ref.is_path(c)])
def test_fit_matches_the_cpu(case):
    X, y, w, Xh, yh, wh = ref.data(case.split("/")[0])
    cpu, gpu, again = fit_both(case, lambda e: e.fit(X, y, Xh, yh, sample_weight=w, holdout_weight=wh,
                                                     **ref.settings(case)))
    for key in ("objective_start", "objective", "holdout_loss_start", "holdout_loss"):
        assert relative(gpu.fit_report_[key], cpu.fit_report_[key]) <= 1e-6, key
    assert relative(ref.leaves(gpu), ref.leaves(cpu)) <= 1e-6
    assert relative(gpu.bias(), cpu.bias()) <= 1e-6
    assert gpu.to_bytes() == again.to_bytes() and gpu.fit_report_ == again.fit_report_  # the same bits every run


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_prune_and_update_match_the_cpu(task):
    X, y, w, Xh, yh, wh = ref.data(task)
    case = f"{task}/fixed-split_budget"
    budget = ref.CASES[case]["split_budget"]
    cpu, gpu, again = fit_both(case, lambda e: e.prune(X, y, Xh, yh, sample_weight=w, holdout_weight=wh,
                                                       split_budget=budget, **ref.settings(case)))
    assert [len(s) for s in gpu.splits()] == [len(s) for s in cpu.splits()]
    assert relative(gpu.prune_report_["objective"], cpu.prune_report_["objective"]) <= 1e-6
    assert gpu.to_bytes() == again.to_bytes()
    for ens in (cpu, gpu):
        ens.update(Xh, yh, steps=3, sample_weight=wh)
    assert relative(gpu.update_report_["objective"], cpu.update_report_["objective"]) <= 1e-6


def test_path_on_threads_is_the_path_on_one_thread():
    """The lambdas of a path on four threads: each fit has its own CUDA stream; the result is that of n_jobs=1."""
    X, y, w, Xh, yh, wh = ref.data("binary")
    fits = []
    for n_jobs in (1, 4):
        ens = ref.ensemble("binary")
        ens.set_backend("cuda")
        fits.append(ens.fit(X, y, Xh, yh, strategy="path", n_jobs=n_jobs, max_iter=40))
    assert fits[0].to_bytes() == fits[1].to_bytes()


def test_ensembles_on_threads_predict_the_same():
    X, y, *_ = ref.data("multiclass")
    ens = ref.ensemble("multiclass")
    ens.set_backend("scalar")
    want = ens.predict_margin(X)
    ens.set_backend("cuda")
    with ThreadPoolExecutor(4) as pool:
        for got in pool.map(lambda _: ens.predict_margin(X), range(8)):
            np.testing.assert_array_equal(got, want)


def test_device_input():
    """A CuPy array in device memory: the same bits as host input, for predictions, leaf indices and a fit."""
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20_000, 6)).astype(np.float32)
    X[::7, 2] = np.nan
    y = X[:, 0] + X[:, 1] ** 2
    cb = CatBoostRegressor(iterations=30, depth=6, verbose=0, random_seed=0, thread_count=1).fit(X[:3000], y[:3000])
    ens = bw.ObliviousTreeEnsemble.from_catboost(cb)
    margin, leaves = ens.predict_margin(X), ens.leaf_index(X)
    with pytest.raises(ValueError, match="needs set_backend"):
        ens.predict_margin(cp.asarray(X))
    ens.set_backend("cuda")
    np.testing.assert_array_equal(ens.predict_margin(cp.asarray(X)), margin)
    np.testing.assert_array_equal(ens.predict_margin(cp.asfortranarray(cp.asarray(X))), margin)
    np.testing.assert_array_equal(ens.leaf_index(cp.asarray(X)), leaves)
    with pytest.raises(ValueError, match="float32"):
        ens.predict_margin(cp.asarray(X, dtype=cp.float64))
    fits = []
    for data in (X[3000:], cp.asarray(X[3000:])):
        fit = bw.ObliviousTreeEnsemble.from_catboost(cb)
        fit.set_backend("cuda")
        fits.append(fit.fit(data, y[3000:], strategy="fixed", lam=1.0).to_bytes())
    assert fits[0] == fits[1]


def test_device_input_needs_a_numeric_model():
    cp = pytest.importorskip("cupy")
    model = Path(__file__).resolve().parent.parent / "examples" / "models" / "binary" / "model.json"
    ens = bw.ObliviousTreeEnsemble.from_catboost_json(model.read_text(encoding="utf-8"))
    ens.set_backend("cuda")
    with pytest.raises(ValueError, match="categorical"):
        ens.predict_margin(cp.zeros((10, 8), dtype=cp.float32))
