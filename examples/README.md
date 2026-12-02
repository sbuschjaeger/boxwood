# Examples

Runnable examples of boxwood, from a Python script to a microcontroller. Each one is a single file that you read
from top to bottom: numbered steps, a comment before each that says what it does and why, and the results printed
as it goes. They share three small CatBoost models, one per task, in [`models/`](models/).

| Example | What it shows | Needs |
|---|---|---|
| [00-prerequisites](00-prerequisites/) | Check the setup; how the data and the models were made | Python, boxwood, CatBoost |
| [01-python-serving](01-python-serving/) | Import, predict, compare with CatBoost, speed, backends, threads, int8, save | Python |
| [02-cpp-serving](02-cpp-serving/) | The same from C++, as a CMake project with `find_package(boxwood)` | CMake, a C++20 compiler |
| [03-refinement](03-refinement/) | Adapt a model to new data: refit, prune, update online | Python |
| [04-esp32](04-esp32/) | Predict on an ESP32, exactly as on the host; in QEMU or on a board | PlatformIO, QEMU (optional) |
| [05-benchmark](05-benchmark/) | Time boxwood against CatBoost on larger models | Python |
| [06-gpu](06-gpu/) | Predict and refit on a CUDA GPU, with the same predictions as on the CPU | boxwood built with CUDA, a CUDA GPU |

Run them from the repository root after `pip install .`, for example:

```bash
python examples/01-python-serving/predict.py
```

The tutorials and how-to guides in `docs/site` show each example in full and explain it. `tests/test_examples.py`
runs all of them, against the development build in `build/release`; CI runs them on every pull request:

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
seventeen, so both read back as the same bits (with Python's `float`, in C and C++ with `strtof` and
`strtod`); `tests/test_example_models.py` compares the predictions with `expected.csv` bit for bit. An
empty numeric field is a missing value. [`00-prerequisites/train_models.py`](00-prerequisites/train_models.py)
writes all of it; with the same CatBoost version (1.2.10) it writes the same files.
