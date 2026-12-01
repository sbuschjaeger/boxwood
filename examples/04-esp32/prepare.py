#!/usr/bin/env python3
"""Write ``include/models.h``: the three example models and their test observations for the firmware.

The ESP32 has no file system with the models on it, so they are compiled into the firmware. Each
model goes in as the bytes of boxwood's ``to_bytes`` (16 to 43 KiB; the CatBoost JSON would be 270 to
470 KiB and need a JSON parser on the device). The test observations and boxwood's reference margins
go in as C++ literals: nine significant digits read back to the same float32, seventeen to the same
float64, so the firmware compares the same bits the host compares.

    python examples/04-esp32/prepare.py
"""

import math
from pathlib import Path

import pandas as pd

import boxwood as bw

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
TASKS = ("regression", "binary", "multiclass")


def literal(value: float, digits: int, suffix: str = "") -> str:
    """A C++ literal of `value`: NAN and INFINITY for the special values."""
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0 else "-INFINITY"
    text = f"{value:.{digits}g}"
    if suffix and not any(c in text for c in ".e"):
        text += ".0"  # 1f is not a float literal, 1.0f is
    return text + suffix


def task_block(task: str) -> "list[str]":
    """The declarations of one task, in a namespace of its name."""
    model = bw.ObliviousTreeEnsemble.from_catboost_json((MODELS / task / "model.json").read_text(encoding="utf-8"))
    info = model.info()
    test = pd.read_csv(MODELS / task / "test.csv", dtype={"color": str, "city": str}, float_precision="round_trip")
    expected = pd.read_csv(MODELS / task / "expected.csv", float_precision="round_trip").to_numpy()
    numeric = test.iloc[:, info["numeric_flat_index"]].to_numpy()
    categorical = test.iloc[:, info["categorical_flat_index"]].to_numpy()
    blob = model.to_bytes()

    lines = [f"namespace {task}_data {{", f"constexpr size_t n_rows = {len(test)};",
             f"constexpr uint32_t n_numeric = {info['n_numeric']};",
             f"constexpr uint32_t n_categorical = {info['n_categorical']};",
             f"constexpr uint32_t n_outputs = {info['n_outputs']};",
             f"alignas(8) const uint8_t model[{len(blob)}] = {{"]
    lines += ["    " + ", ".join(str(b) for b in blob[i:i + 24]) + "," for i in range(0, len(blob), 24)]
    lines.append("};")
    lines.append("const float numeric[n_rows * n_numeric] = {")
    lines += ["    " + ", ".join(literal(float(v), 9, "f") for v in row) + "," for row in numeric]
    lines.append("};")
    lines.append("// One column of n_rows values per categorical feature, in the model's order.")
    lines.append("const std::string_view categorical[n_categorical * n_rows] = {")
    lines += ["    " + ", ".join(f'"{v}"' for v in column) + "," for column in categorical.T]
    lines.append("};")
    lines.append("const double expected[n_rows * n_outputs] = {")
    lines += ["    " + ", ".join(literal(float(v), 17) for v in row) + "," for row in expected]
    lines.append("};")
    lines.append(f"}}  // namespace {task}_data")
    return lines


def main() -> None:
    out = HERE / "include" / "models.h"
    out.parent.mkdir(exist_ok=True)
    lines = ["// Written by prepare.py from examples/models; do not edit.", "#pragma once", "",
             "#include <cmath>", "#include <cstddef>", "#include <cstdint>", "#include <string_view>", "",
             "namespace models {", ""]
    for task in TASKS:
        lines += task_block(task) + [""]
    lines += ["/// One model with its test observations and the margins the host computed for them.",
              "struct Task {",
              "  const char* name;",
              "  const uint8_t* model;  // the bytes of to_bytes",
              "  size_t model_size;",
              "  size_t n_rows;",
              "  uint32_t n_numeric, n_categorical, n_outputs;",
              "  const float* numeric;               // n_rows x n_numeric, row-major",
              "  const std::string_view* categorical;  // n_categorical columns of n_rows values",
              "  const double* expected;             // n_rows x n_outputs",
              "};",
              "",
              "const Task tasks[] = {"]
    for task in TASKS:
        d = f"{task}_data::"
        lines.append(f'    {{"{task}", {d}model, sizeof {d}model, {d}n_rows, {d}n_numeric, {d}n_categorical, '
                     f'{d}n_outputs, {d}numeric, {d}categorical, {d}expected}},')
    lines += ["};", "", "}  // namespace models"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(HERE)} ({out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
