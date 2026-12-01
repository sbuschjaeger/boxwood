# Run on a microcontroller

boxwood's scalar backend is plain C++20 without SIMD, so the library builds for microcontrollers, and a model
predicts there exactly the margins it predicts on the host. The example
[`examples/04-esp32`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/04-esp32) runs the example binary
classifier on an ESP32 (Xtensa LX6, the Arduino core under PlatformIO) and compares every margin with the host's as
IEEE-754 bits; CI runs it in Espressif's QEMU.

## Add the library

`library.json` in the repository root makes boxwood a PlatformIO library: the sources in `src/` without the SIMD
backends, the API in `include/`, and the flags every target needs (`BOXWOOD_SIMD_none`, `-ffp-contract=off` so
that no float64 sum is fused into a multiply-add, C++20). A project points `lib_deps` at a checkout:

```ini
--8<-- "examples/04-esp32/platformio.ini"
```

Other build systems compile the same files: every `.cpp` under `src/` except `src/kernels/avx2.cpp`,
`avx512.cpp`, `avx512_vbmi.cpp` and `neon.cpp`, with `src/` and `include/` on the include path and the flags above.

## Ship the model as bytes

A device rarely has the CatBoost JSON on a file system, and parsing it needs far more memory than the model.
Convert the model once on the host with `to_bytes()`, compile the bytes into the firmware, and load them with
`from_bytes()`. The example's `prepare.py` does this. It writes `include/model.h` with the model's bytes, the
test observations and the margins the host computed for them:

```bash
python examples/04-esp32/prepare.py      # writes include/model.h
pio run -d examples/04-esp32             # cross-builds the firmware
python examples/04-esp32/run_qemu.py     # runs it in Espressif's QEMU; or on a board:
pio run -d examples/04-esp32 -t upload -t monitor
```

The firmware then predicts like any other C++ program:

```cpp
--8<-- "examples/04-esp32/src/main.cpp"
```

## Memory

The model takes 17 kB as bytes, against 270 kB of CatBoost JSON. A prediction runs on the calling task. boxwood
starts threads only with `set_threads(n)` for n > 1. With a workspace made up front, as above, the predictions
allocate nothing.
