# 04: Predict on an ESP32

boxwood's scalar backend is plain C++20, so the library builds for microcontrollers. The firmware in
[`src/main.cpp`](src/main.cpp) does the following:

1. loads the binary model from bytes compiled into it;
2. predicts the test observations;
3. checks that every margin is exactly the one the host computed;
4. times one prediction.

```bash
python examples/04-esp32/prepare.py      # writes include/model.h: the model's bytes, the observations, the host's margins
pio run -d examples/04-esp32             # cross-builds the firmware
python examples/04-esp32/run_qemu.py     # runs it in Espressif's QEMU
```

To run it on a board, flash it and watch the serial port with `pio run -d examples/04-esp32 -t upload -t monitor`.

`library.json` in the repository root makes boxwood a PlatformIO library, and
[`platformio.ini`](platformio.ini) links it in place. [`run_qemu.py`](run_qemu.py) boots the firmware in
[Espressif's QEMU](https://github.com/espressif/qemu) (`qemu-system-xtensa`; give `--qemu` or put it on PATH) and
exits with 0 when the firmware prints PASS. CI runs it on every pull request. The how-to guide
[Run on a microcontroller](../../docs/site/how-to/microcontroller.md) explains it.
