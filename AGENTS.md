# Agent instructions (read before coding)

boxwood is a C++20 library for oblivious tree ensembles imported from CatBoost, with a nanobind Python package.
How it works is in `docs/site/explanations`.

- Python: use `.venv/bin/python` of this repository (`cmake --preset` configures with it; a symlink to another
  venv works).
- Build directories: `build/<preset>` only (`cmake --preset <name>`).
- Tests: `(cd build/<preset> && ctest)` and `.venv/bin/python -m pytest tests` (needs `build/release`).

## Code rules and style

`STYLE.md` holds all rules for the code (C++ and Python): naming, types, errors, the kernel rules, comments,
formatting. Format changed C++ files with `clang-format -i` (`.clang-format`); the naming check is `clang-tidy`
(`.clang-tidy`, see `STYLE.md`). The numeric rules of `docs/site/explanations/numerics.md` apply to every function
that sums, fits or compares with CatBoost: every backend returns the same bits.

## When you finish

Print a short summary: files created and changed, how you tested (commands and results), open problems.
