# Use boxwood from C++

The library is C++20 with no dependencies beyond the standard library. Everything public is in
`include/boxwood/ensemble.hpp` (the `ObliviousTreeEnsemble` class and the `Batch` of observations) and
`include/boxwood/error.hpp` (`boxwood::Error`).

## Add it to a CMake project

Install boxwood once and find it as a CMake package:

```bash
cmake --preset release && cmake --build build/release
cmake --install build/release --prefix /opt/boxwood    # library, headers, CMake package
```

```cmake
find_package(boxwood 0.1 CONFIG REQUIRED)              # configure with -DCMAKE_PREFIX_PATH=/opt/boxwood
target_link_libraries(my_app PRIVATE boxwood::boxwood)
```

Or build it inside your project from a checkout; as a subproject it builds only the library (no tests, no Python
module):

```cmake
add_subdirectory(boxwood EXCLUDE_FROM_ALL)
target_link_libraries(my_app PRIVATE boxwood::boxwood)
```

`boxwood::boxwood` is a static library target with its include directory attached. The SIMD backends are compiled
with their own flags and chosen at run time, so the rest of your project needs no special flags. The example
`examples/02-cpp-serving` in the repository is a complete project of this kind.

## Load a model and predict

The code below is from
[`examples/02-cpp-serving/serve.cpp`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/02-cpp-serving), a
stand-alone CMake project that predicts the three example models and compares the margins with the reference bit
for bit. Export the CatBoost model as JSON in Python (`model.save_model("model.json", format="json")`, with the
training pool if the model has categorical features), and import it:

```cpp
--8<-- "examples/02-cpp-serving/serve.cpp:load"
```

Then fill a `Batch` with the observations and predict:

```cpp
--8<-- "examples/02-cpp-serving/serve.cpp:predict"
```

`predict` gives the output of the task instead of the margin (identity, sigmoid or softmax). The example prints:

```text
regression 100 trees, 1 output(s): bit-exact on 206 rows, 17366 bytes, one row 0.4 us
binary     100 trees, 1 output(s): bit-exact on 206 rows, 17279 bytes, one row 0.5 us
multiclass 100 trees, 3 output(s): bit-exact on 206 rows, 43522 bytes, one row 0.4 us
error: batch.numeric size does not match n * n_numeric
error: array does not fit the remaining bytes
all checks passed
```

## The Batch

| field | content |
|---|---|
| `numeric` | n × n_numeric float32 values, observation-major; NaN = missing |
| `n` | the number of observations |
| `categorical` | one span of n values per categorical feature (CatBoost's order), or one dictionary per feature |
| `y`, `weight` | the target and the observation weights, for `fit` and `update` only |
| `categorical_codes` | optional: one span of n codes per categorical feature into its dictionary |

The spans point at your memory; the `Batch` copies nothing. `info().numeric_flat_index` and
`categorical_flat_index` give the CatBoost column of every numeric and categorical feature, so you can pick the
columns out of a wider table (the example's CSV files have CatBoost's column order).

Categorical values can also come dictionary-encoded: each distinct value is then hashed once per call, not once
per observation, and the margins are the same bits:

```cpp
--8<-- "examples/02-cpp-serving/serve.cpp:encoded"
```

## One observation per call

A server answering single requests reuses one `Batch` and points it at each observation in turn:

```cpp
--8<-- "examples/02-cpp-serving/serve.cpp:single"
```

With the workspace made up front, such a loop allocates no memory, not even on its first call; make it after
`set_threads`, `set_backend` and `set_leaf_type`, which change what a call needs. Without a workspace argument, a
prediction uses a workspace of the calling thread, which allocates on its first call only. A workspace serves one
call at a time; give each thread its own.

## Save and load

```cpp
--8<-- "examples/02-cpp-serving/serve.cpp:bytes"
```

The bytes are the format of Python's `to_bytes`, so a model refit in Python can be deployed to C++ (see
[Save and load a model](save-load.md)).

## Errors

Every check happens at the API boundary (import, `from_bytes`, the shapes of the inputs) and throws
`boxwood::Error`, a `std::runtime_error`. The kernels do not check and do not throw.

```cpp
--8<-- "examples/02-cpp-serving/serve.cpp:errors"
```

## Threads and backends

`set_threads(n)` and `set_backend("avx2")` work as in Python (see [Fast inference](../tutorials/fast-inference.md)).
A const `ObliviousTreeEnsemble` can be shared between threads for prediction.

The full C++ API is in the [C++ reference](../reference/cpp.md).
