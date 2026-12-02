"""A CPU fit gives the same bits on every system, compiler and CPU, and for every number of threads.

The fit uses no function of the math library (exp and log are its own, see src/fit/losses.hpp) and sums in an
order fixed by the number of observations, so every system computes the same bits. tests/reference/fit_bits.json
holds the SHA-256 of the fitted models of the cases below; CI compares on every system of its matrix. A build with
BOXWOOD_FMA (bw.bit_exact() false) fuses multiply-adds and is skipped.

Rewrite the reference after a deliberate change of the fit's arithmetic: python tests/test_fit_bits.py
"""

import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conftest  # noqa: E402, F401  (puts the tested package on the path, also when run as a script)
import test_refit_reference as ref  # noqa: E402

import boxwood as bw  # noqa: E402

REFERENCE = pathlib.Path(__file__).resolve().parent / "reference" / "fit_bits.json"


def larger_data(task):
    """9,000 observations (three chunks of the fit) from numpy's seeded generator, which gives the same numbers on
    every system; the features of the reference data, the targets of a fixed rule."""
    X, *_ = ref.data(task)
    rng = np.random.default_rng(11)
    Xl = (X[rng.integers(0, len(X), 9_000)] + rng.normal(scale=0.1, size=(9_000, X.shape[1]))).astype(np.float32)
    s = Xl[:, 0] - Xl[:, 1] + 0.5 * Xl[:, 2]
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-0.5, 0.5]).astype(float)}
    return Xl, y[task]


def cases():
    """name -> a function that fits and returns the fitted ensemble."""
    out = {}
    for task in ("regression", "binary", "multiclass"):
        X, y, w, Xh, yh, wh = ref.data(task)
        for optimizer in ("tree_newton", "adam", "gradient_descent"):
            out[f"{task}/{optimizer}"] = (
                lambda X=X, y=y, w=w, Xh=Xh, yh=yh, wh=wh, task=task, optimizer=optimizer:
                ref.ensemble(task).fit(X, y, Xh, yh, sample_weight=w, holdout_weight=wh, strategy="fixed",
                                       lam=1e-2, optimizer=optimizer, max_iter=20))
        out[f"{task}/prune"] = (lambda X=X, y=y, task=task:
                                ref.ensemble(task).prune(X, y, split_budget=40, strategy="fixed", lam=1e-2, max_iter=10))
        Xl, yl = larger_data(task)
        for threads in (1, 3):
            def large(Xl=Xl, yl=yl, task=task, threads=threads):
                ens = ref.ensemble(task)
                ens.set_threads(threads)
                ens.fit(Xl, yl, strategy="fixed", lam=1e-2, max_iter=5)
                return ens.update(Xl[:3000], yl[:3000], steps=2, lam=1e-2)
            out[f"{task}/9000-observations/{threads}-threads"] = large
    return out


def digest(ens):
    return hashlib.sha256(ens.to_bytes()).hexdigest()


@pytest.mark.skipif(not bw.bit_exact(), reason="a build with BOXWOOD_FMA fuses multiply-adds")
@pytest.mark.parametrize("name", sorted(cases()))
def test_same_bits_everywhere(name):
    want = json.loads(REFERENCE.read_text(encoding="utf-8"))
    assert digest(cases()[name]()) == want[name]


def test_threads_change_no_bit():
    for task in ("regression", "binary", "multiclass"):
        fits = cases()
        assert digest(fits[f"{task}/9000-observations/1-threads"]()) == digest(fits[f"{task}/9000-observations/3-threads"]())


if __name__ == "__main__":
    REFERENCE.write_text(json.dumps({name: digest(fit()) for name, fit in sorted(cases().items())}, indent=1) + "\n",
                         encoding="utf-8")
    print(f"wrote {REFERENCE}")
