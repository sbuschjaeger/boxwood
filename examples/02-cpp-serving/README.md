# 02: Serve a model from C++

[`main.cpp`](main.cpp) does the same from C++:

1. import the CatBoost model;
2. put the test observations into a `boxwood::Batch`;
3. predict;
4. time a batch and single observations;
5. save the model as bytes.

[`CMakeLists.txt`](CMakeLists.txt) makes it a stand-alone project that finds an installed boxwood with
`find_package(boxwood)`.

```bash
# in the repository root: build boxwood and install it
cmake --preset release && cmake --build build/release
cmake --install build/release --prefix "$HOME/.local/boxwood"

cmake -S examples/02-cpp-serving -B build/example -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/.local/boxwood"
cmake --build build/example
build/example/main examples/models/binary
```

The how-to guide [Use boxwood from C++](../../docs/site/how-to/cpp.md) explains it.
