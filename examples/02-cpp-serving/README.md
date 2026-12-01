# 02 — Serve a model from C++

[`serve.cpp`](serve.cpp) is a stand-alone CMake project that uses an installed boxwood through
`find_package(boxwood)`. For each model it imports the CatBoost JSON, reads `test.csv`, predicts all
observations with a workspace made up front (the call then allocates nothing) and compares the
margins with `expected.csv` bit for bit; then it checks a model saved with `to_bytes` and loaded with
`from_bytes`, and predicts one observation per call, as a server answering single requests.

```bash
# in the repository root: build boxwood and install it
cmake --preset release && cmake --build build/release
cmake --install build/release --prefix "$HOME/.local/boxwood"

cmake -S examples/02-cpp-serving -B build/serve -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/.local/boxwood"
cmake --build build/serve
build/serve/serve examples/models
```

```text
regression 100 trees, 1 output(s): bit-exact on 206 rows, 17366 bytes, one row 0.5 us
binary     100 trees, 1 output(s): bit-exact on 206 rows, 17279 bytes, one row 0.5 us
multiclass 100 trees, 3 output(s): bit-exact on 206 rows, 43522 bytes, one row 0.4 us
all checks passed
```

The installed package defines the static library target `boxwood::boxwood` with its include
directory. Without installing, `add_subdirectory(path/to/boxwood boxwood EXCLUDE_FROM_ALL)` defines the
same target and builds only the library. The columns of the CSV files are in CatBoost's column order,
so `info().numeric_flat_index` and `info().categorical_flat_index` say which column feeds which
feature of the `Batch`.
