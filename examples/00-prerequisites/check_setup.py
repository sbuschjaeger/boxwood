#!/usr/bin/env python3
"""Report which examples this machine can run.

Checks the Python packages (boxwood, CatBoost, numpy, pandas), the prediction backends of this CPU,
and the tools of the other examples: CMake and a C++20 compiler (02), PlatformIO and Espressif's
QEMU (04). Exits with an error only if boxwood itself cannot be imported, the one thing every
example needs.

    python examples/00-prerequisites/check_setup.py
"""

import importlib
import shutil
import sys


def version(module: str) -> "str | None":
    """The version of `module`, or None if it cannot be imported."""
    try:
        return getattr(importlib.import_module(module), "__version__", "installed")
    except ImportError:
        return None


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    for module in ("boxwood", "catboost", "numpy", "pandas"):
        print(f"  {module:<10} {version(module) or 'missing'}")
    if version("boxwood") is None:
        print("boxwood is missing: run 'pip install .' in the repository (see README.md)")
        return 1
    import boxwood as bw  # noqa: PLC0415

    print(f"  backends   {', '.join(bw.backends())}")
    tools = {
        "02 C++ serving": ["cmake", "c++"],
        "04 ESP32": ["pio", "qemu-system-xtensa"],
    }
    for example, names in tools.items():
        found = {name: shutil.which(name) for name in names}
        state = ", ".join(f"{name} {'found' if path else 'missing'}" for name, path in found.items())
        print(f"{example:<16} {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
