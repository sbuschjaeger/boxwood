#!/usr/bin/env python3
"""Run the built firmware in Espressif's QEMU and wait for its PASS or FAIL line.

QEMU boots an ESP32 from a 4 MB flash image, as the chip boots from its flash: the second-stage
bootloader at 0x1000, the partition table at 0x8000 and the application at 0x10000 (the offsets
of PlatformIO's esp32dev board), the rest erased (0xFF). The firmware's serial output goes to this
script, which prints it and exits with 0 on "PASS", 1 on "FAIL" or a timeout.

QEMU is Espressif's fork (https://github.com/espressif/qemu, ``qemu-system-xtensa``); give its path
with ``--qemu`` or put it on PATH. Timings printed under QEMU are not the chip's.

    pio run -d examples/04-esp32
    python examples/04-esp32/run_qemu.py
"""

import argparse
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

BUILD = Path(__file__).resolve().parent / ".pio" / "build" / "esp32dev"
FLASH_SIZE = 4 * 1024 * 1024
IMAGES = {0x1000: "bootloader.bin", 0x8000: "partitions.bin", 0x10000: "firmware.bin"}


def flash_image(build: Path) -> Path:
    """Write ``flash.bin``: the images of `build` at their offsets in an erased 4 MB flash."""
    flash = bytearray(b"\xff" * FLASH_SIZE)
    for offset, name in IMAGES.items():
        data = (build / name).read_bytes()
        flash[offset:offset + len(data)] = data
    path = build / "flash.bin"
    path.write_bytes(flash)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qemu", default=shutil.which("qemu-system-xtensa"), help="path of qemu-system-xtensa")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for PASS or FAIL")
    args = parser.parse_args()
    if not args.qemu:
        print("qemu-system-xtensa not found: pass --qemu or put Espressif's QEMU on PATH", file=sys.stderr)
        return 2
    if not (BUILD / "firmware.bin").exists():
        print(f"{BUILD / 'firmware.bin'} is missing: build it with 'pio run -d examples/04-esp32'", file=sys.stderr)
        return 2

    command = [args.qemu, "-nographic", "-machine", "esp32",
               "-drive", f"file={flash_image(BUILD)},if=mtd,format=raw",
               # The emulated chip is slower than the real one; the watchdogs would reset it.
               "-global", "driver=timer.esp32.timg,property=wdt_disable,value=true"]
    qemu = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            text=True, errors="replace")
    result = {"code": 1}

    def read() -> None:
        for line in qemu.stdout:
            print(line, end="", flush=True)
            if line.strip() in ("PASS", "FAIL"):
                result["code"] = 0 if line.strip() == "PASS" else 1
                return

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    start = time.monotonic()
    reader.join(args.timeout)
    timed_out = reader.is_alive()
    qemu.kill()
    qemu.wait()
    if timed_out:
        print(f"no PASS or FAIL after {time.monotonic() - start:.0f} s", file=sys.stderr)
        return 1
    return result["code"]


if __name__ == "__main__":
    sys.exit(main())
