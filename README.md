# boxwood

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[Documentation](https://sbuschjaeger.github.io/boxwood/)** |
**[Getting started](https://sbuschjaeger.github.io/boxwood/getting-started/)** |
**[Tutorials](https://sbuschjaeger.github.io/boxwood/tutorials/)** |
**[How-to guides](https://sbuschjaeger.github.io/boxwood/how-to/)** |
**[Explanations](https://sbuschjaeger.github.io/boxwood/explanations/)** |
**[Python API](https://sbuschjaeger.github.io/boxwood/reference/python/)**

boxwood runs inference for oblivious tree ensembles imported from CatBoost. It supports numeric
features, one-hot categorical features, and CatBoost's CTR tables. You can refit the leaf values
on new data, prune the ensemble to a split budget, and update the leaves online.

The C++20 library uses AVX2 and AVX-512 on x86-64, NEON for int8 leaves on 64-bit ARM, and
a portable scalar backend; an optional CUDA backend runs prediction and refinement on a GPU. The
Python package wraps the library with nanobind.

In a single-threaded regression benchmark on an AMD Ryzen AI Max+ 395, the AVX-512 float32
backend took 20 µs for one observation and 8.3 ms for 50,000 observations. CatBoost took
102 µs and 26.1 ms respectively on the same model. [Benchmark details](https://sbuschjaeger.github.io/boxwood/reference/performance/)

## Install

From the repository root, use Python 3.10 or newer and a C++20 compiler such as GCC, Clang,
or MSVC. pip builds the extension with CMake 3.21 or newer.

```bash
python -m pip install .
```

## Quick start

Train a small CatBoost model, import it, and compare raw predictions. Then refit the leaves
on another sample and prune a fresh copy to a budget of 200 split evaluations per prediction.

```python
import numpy as np
from catboost import CatBoostRegressor
import boxwood as bw

rng = np.random.default_rng(0)
X = rng.normal(size=(2500, 4)).astype(np.float32)
y = 2 * X[:, 0] + X[:, 1] ** 2 + rng.normal(scale=0.3, size=len(X))
X_train, X_refit, X_hold = np.split(X, [500, 2000])
y_train, y_refit, y_hold = np.split(y, [500, 2000])

cb = CatBoostRegressor(
    iterations=100, depth=4, verbose=False, random_seed=0,
    thread_count=1, allow_writing_files=False,
).fit(X_train, y_train)

model = bw.ObliviousTreeEnsemble.from_catboost(cb)
margin = model.predict_margin(X_hold)[:, 0]
np.testing.assert_allclose(
    margin, cb.predict(X_hold, prediction_type="RawFormulaVal"), atol=1e-5, rtol=0,
)

model.fit(X_refit, y_refit, X_hold, y_hold, strategy="path")

pruned = bw.ObliviousTreeEnsemble.from_catboost(cb)
report = pruned.prune(X_refit, y_refit, X_hold, y_hold, split_budget=200).prune_report_
print(report["splits_used"], "of", model.info()["n_splits"], "splits")
```

## Examples

[`examples/`](examples/) has short, commented examples on three shared models (regression, binary,
multiclass): serving from Python, serving from C++ with `find_package(boxwood)`, refining a model to
new data, predicting on an ESP32 microcontroller, a benchmark against CatBoost, and prediction and
refinement on a CUDA GPU. CI runs them all; its machines have no GPU, so there the GPU example only
reports that.

## Documentation

The documentation is at https://sbuschjaeger.github.io/boxwood/, built from `docs/site` on every push to `main`.
To build it locally:

On Python 3.11 and newer, the standard installation also installs Zensical and the API
documentation dependencies. Run either command from the repository root.

```bash
python -m zensical serve          # Live preview
python -m zensical build --clean  # HTML in build/site
```

## License

[MIT](LICENSE)
