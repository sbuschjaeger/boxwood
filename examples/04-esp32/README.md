# 04 — Predict on an ESP32

boxwood's scalar backend is plain C++20, so the library builds for microcontrollers. This
example predicts the three models on an ESP32 (Xtensa LX6, Arduino core under PlatformIO) and compares
the margins with the host's as IEEE-754 bits: the same model on another CPU gives exactly the same
predictions.

```bash
python examples/04-esp32/prepare.py      # include/models.h: the models, test rows, expected margins
pio run -d examples/04-esp32             # cross-build
python examples/04-esp32/run_qemu.py     # run in Espressif's QEMU
```

In QEMU (the times are the emulator's, not the chip's):

```text
boxwood on ESP32: the example models with the scalar backend
regression 100 trees: 206 of 206 rows bit-exact, 17366 bytes, one row 24 us
binary     100 trees: 206 of 206 rows bit-exact, 17279 bytes, one row 28 us
multiclass 100 trees: 206 of 206 rows bit-exact, 43522 bytes, one row 53 us
PASS
```

On a board, flash and watch the serial port with `pio run -d examples/04-esp32 -t upload -t monitor`.

- **The library.** `library.json` in the repository root makes boxwood a PlatformIO library:
  `src/` without the SIMD backends, `include/` for the API, and the flags every target needs
  (`BOXWOOD_SIMD_none`, `-ffp-contract=off` so no float64 sum is fused, C++20).
  [`platformio.ini`](platformio.ini) links it in place with `lib_deps = boxwood=symlink://../..`; another
  project can point at a checkout or at the git repository the same way.
- **The model.** The firmware has no file system with the models on it, so
  [`prepare.py`](prepare.py) compiles them in: each model as the bytes of `to_bytes` (17 to 43 KB; the
  CatBoost JSON would need a JSON parser and far more memory), loaded with `from_bytes`.
- **The memory.** The firmware with all three models uses about 31 KB of RAM and 450 KB of flash of
  the 320 KB and 1.3 MB an esp32dev board has. A prediction runs on the calling task; boxwood starts
  threads only with `set_threads(n > 1)`.
- **QEMU.** [`run_qemu.py`](run_qemu.py) writes the flash image (bootloader, partition table,
  application) and boots it in [Espressif's QEMU](https://github.com/espressif/qemu)
  (`qemu-system-xtensa`, give `--qemu` or put it on PATH); it exits with 0 on PASS. CI runs it on every
  pull request. The times QEMU prints are not the chip's.
