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

## The example

[`examples/02-cpp-serving`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/02-cpp-serving) is a
stand-alone CMake project of this kind. Its `main.cpp` imports the example binary classifier from CatBoost's JSON
file, reads the test observations into a `Batch`, predicts them all at once and one at a time, and saves the
model as bytes. Export the CatBoost model in Python with `model.save_model("model.json", format="json")`. If the
model has categorical features, pass the training pool as well (`pool=`). Then build and run the example:

```bash
cmake --install build/release --prefix /tmp/boxwood
cmake -S examples/02-cpp-serving -B build/example -DCMAKE_PREFIX_PATH=/tmp/boxwood
cmake --build build/example && build/example/main examples/models/binary
```

```cpp
--8<-- "examples/02-cpp-serving/main.cpp"
```

It prints:

```text
1. imported a model with 100 trees, 6 numeric and 2 categorical features
2. read 206 observations
3. the first three probabilities: 0.295 0.167 0.620
4. 206 observations in one call: 39.0 us
   one observation per call: 0.4 us each
5. saved 17279 bytes; the loaded model predicts the same: yes
```

These are the probabilities the Python example prints: the same library computes the same bits.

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
columns out of a wider table (the example's CSV file has CatBoost's column order).

Categorical values can also come dictionary-encoded, which is faster for many observations: for each feature,
`categorical[c]` holds the distinct values (the dictionary) and `categorical_codes[c]` holds n indices into it.
Each distinct value is then hashed once per call instead of once per observation, and the margins are the same
bits.

## Workspaces

A `Workspace` holds the scratch memory of a prediction. With a workspace made up front, as in the example, a
prediction allocates no memory, not even on its first call. Make it after `set_threads`, `set_backend` and
`set_leaf_type`, because they change what a call needs. Without a workspace argument, a prediction uses a
workspace of the calling thread, which allocates on its first call only. A workspace serves one call at a time,
so give each thread its own.

## Save and load

`to_bytes()` and `from_bytes()` use the format of Python's `to_bytes`. So a model refit in Python can be deployed
to C++ (see [Save and load a model](save-load.md)).

## Errors

Every check happens at the API boundary and throws `boxwood::Error`, a `std::runtime_error`. That covers the
import, `from_bytes` with damaged or truncated bytes, and a `Batch` whose spans don't match `n` and the model. The
kernels don't check and don't throw.

## Threads and backends

`set_threads(n)` and `set_backend("avx2")` work as in Python (see [Serve a model from Python](../tutorials/serve-python.md#5-backends-and-threads)).
A const `ObliviousTreeEnsemble` can be shared between threads for prediction.

The full C++ API is in the [C++ reference](../reference/cpp.md).
