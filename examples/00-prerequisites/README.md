# 00 — Prerequisites

Every example needs Python 3.10 or newer with boxwood and CatBoost. From the repository root:

```bash
python -m pip install .
python examples/00-prerequisites/check_setup.py
```

`check_setup.py` prints the versions, the prediction backends of this CPU and which tools of the
other examples it finds: CMake and a C++20 compiler for [02](../02-cpp-serving/), PlatformIO and
Espressif's QEMU for [04](../04-esp32/).

## The shared models

[`train_models.py`](train_models.py) made the data and the models in [`../models`](../models/): it
draws the features with a fixed seed, computes the targets from a known formula (and a drifted one
for `new.csv`), trains one CatBoost model per task on one thread, and writes boxwood's margins of the
test observations as the reference. The files are committed, so the other examples need no training;
run it to see how they were made, or to change them:

```bash
python examples/00-prerequisites/train_models.py --out /tmp/models   # leaves examples/models alone
```

With CatBoost 1.2.10 it writes the committed files again; only the model's `model_guid` and
`train_finish_time` differ from run to run.
