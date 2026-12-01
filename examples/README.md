# Examples

Runnable examples of boxwood, from a Python script to a microcontroller. They share three small
CatBoost models, one per task, and every example checks its own results and exits with an error if a
check fails. `tests/test_examples.py` runs them all, so they are also boxwood's end-to-end tests, and
CI runs them on every pull request. The tutorials and how-to guides in `docs/site` include their code
(the sections between `--8<--` markers), so the code in the documentation is the code that runs.

| Example | What it shows | Needs |
|---|---|---|
| [00-prerequisites](00-prerequisites/) | Check the setup; how the data and the models were made | Python, boxwood, CatBoost |
| [01-python-serving](01-python-serving/) | Import, predict, backends, threads, save and load, int8, timings; an HTTP server | Python |
| [02-cpp-serving](02-cpp-serving/) | The same from C++: `find_package(boxwood)`, a workspace, dictionary-encoded input, `from_bytes`, errors | CMake, a C++20 compiler |
| [03-refinement](03-refinement/) | Refit the leaves to new data, prune, update online, int8 | Python |
| [04-esp32](04-esp32/) | Predict on an ESP32, bit-exact with the host; run in QEMU or on a board | PlatformIO, QEMU (optional) |

Run them from the repository root after `pip install .`:

```bash
python examples/00-prerequisites/check_setup.py
python examples/01-python-serving/predict.py
python examples/03-refinement/fit.py
```

or all at once, against the development build in `build/release` (see `docs/site/getting-started.md`):

```bash
python -m pytest tests/test_examples.py -rs
```

## The models

[`models/`](models/) holds one directory per task (`regression`, `binary` with a log loss, `multiclass`
with three classes). Each model has 100 trees of depth 5 on eight features: six numeric ones
(`x0`..`x5`, 5% of `x5` missing) and two categorical ones, `color` (four values, which CatBoost
one-hot encodes) and `city` (twelve values, which CatBoost encodes with CTR statistics, also in
combination with `color`).

| File | Content |
|---|---|
| `model.json` | The CatBoost model, `save_model(format="json")` |
| `train.csv` | The 2,000 observations it was trained on, with the target `y` |
| `new.csv` | 1,500 observations after the target drifted, for the refinement example |
| `test.csv` | 200 observations of the training distribution and 6 edge cases: missing and infinite values, a value at a border, unseen categories |
| `expected.csv` | boxwood's margins of `test.csv`, one column per output |

Everything is text. Features are float32 with nine significant digits and margins float64 with
seventeen, so both read back as the same bits (in pandas with `float_precision="round_trip"`, in C and
C++ with `strtof` and `strtod`); the serving examples compare with `expected.csv` bit for bit. An
empty numeric field is a missing value. [`00-prerequisites/train_models.py`](00-prerequisites/train_models.py)
writes all of it; with the same CatBoost version (1.2.10) it writes the same files.
