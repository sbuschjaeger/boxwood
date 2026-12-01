"""Write include/model.h: the binary model and its test observations, compiled into the firmware.

A microcontroller has no file system with the model on it, so the model goes into the firmware as
a byte array: the output of to_bytes() (17 KiB; the CatBoost JSON file is 270 KiB and would need a
JSON parser on the device). The test observations go in as well, together with the margins boxwood
computes for them here on the host, so the firmware can check that it computes the same numbers.

    python examples/04-esp32/prepare.py
"""

import math
from pathlib import Path

import pandas as pd

import boxwood as bw

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "models" / "binary"


def c_float(value, suffix=""):
    """A C++ literal for a float: nine significant digits give back the same float32, seventeen
    (for the double margins) the same float64."""
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0 else "-INFINITY"
    text = f"{value:.9g}" if suffix else f"{value:.17g}"
    if "." not in text and "e" not in text:
        text += ".0"  # 1.0f is a float literal, 1f is not
    return text + suffix


model = bw.ObliviousTreeEnsemble.from_catboost_json((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
test = pd.read_csv(MODEL_DIR / "test.csv", dtype={"color": str, "city": str}).drop(columns="y")
margin = model.predict_margin(test)
blob = model.to_bytes()
numeric = test[["x0", "x1", "x2", "x3", "x4", "x5"]].to_numpy()

lines = [
    "// Written by prepare.py from examples/models/binary; do not edit.",
    "#pragma once",
    "#include <cmath>",
    "#include <cstddef>",
    "#include <cstdint>",
    "#include <string_view>",
    "",
    f"constexpr size_t n_rows = {len(test)};",
    "",
    "// The model: the bytes of to_bytes().",
    f"alignas(8) const uint8_t model_bytes[{len(blob)}] = {{",
    *("    " + ", ".join(str(b) for b in blob[i:i + 24]) + "," for i in range(0, len(blob), 24)),
    "};",
    "",
    "// The observations: six numbers per row, then one array per categorical feature.",
    "const float numeric[n_rows * 6] = {",
    *("    " + ", ".join(c_float(float(v), "f") for v in row) + "," for row in numeric),
    "};",
    "const std::string_view color[n_rows] = {" + ", ".join(f'"{v}"' for v in test["color"]) + "};",
    "const std::string_view city[n_rows] = {" + ", ".join(f'"{v}"' for v in test["city"]) + "};",
    "",
    "// The margins boxwood computed on the host.",
    "const double host_margin[n_rows] = {",
    *("    " + ", ".join(c_float(float(v)) for v in margin[i:i + 6, 0]) + "," for i in range(0, len(margin), 6)),
    "};",
]
out = HERE / "include" / "model.h"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {out.relative_to(HERE)}: a model of {len(blob)} bytes and {len(test)} observations")
