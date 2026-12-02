"""The examples as end-to-end tests: every example runs as a user would run it and must succeed.

The examples only demonstrate, so a test here runs one and checks that it got to its last step. The
bit-exact checks of the example models are in test_example_models.py. The Python examples run
against the package of ``build/release`` (conftest.py), the C++ example against boxwood installed
from ``build/release`` into a temporary prefix, the ESP32 example in PlatformIO and, if it is on
PATH, Espressif's QEMU.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import catboost
import pytest
from conftest import PKG_DIR

import boxwood as bw

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
MODELS = EXAMPLES / "models"
# The build tree of the tested package (build/<preset>/python), else build/release.
BUILD = PKG_DIR.parent if (PKG_DIR.parent / "CMakeCache.txt").exists() else ROOT / "build" / "release"
TASKS = ("regression", "binary", "multiclass")


def run(*command, cwd=ROOT, timeout=600) -> str:
    """Run `command` with the package of build/release importable; fail with its output if it fails."""
    env = {**os.environ, "PYTHONPATH": str(PKG_DIR), "OPENBLAS_NUM_THREADS": "1"}
    done = subprocess.run([str(c) for c in command], cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=timeout)
    assert done.returncode == 0, f"{command} failed:\n{done.stdout}\n{done.stderr}"
    return done.stdout


def python(script: str, *args) -> str:
    return run(sys.executable, EXAMPLES / script, *args)


def model_without_run_info(path: Path) -> dict:
    """The model JSON without the fields that differ between two identical trainings."""
    model = json.loads(path.read_text(encoding="utf-8"))
    for key in ("model_guid", "train_finish_time"):
        model["model_info"].pop(key)
    return model


def test_check_setup():
    assert "backends" in python("00-prerequisites/check_setup.py")


def test_train_models_reproduces_the_committed_models(tmp_path):
    """train_models.py writes the committed data, and with the CatBoost version that trained them on
    Linux x86-64, the committed models and reference margins."""
    python("00-prerequisites/train_models.py", "--out", tmp_path)
    for task in TASKS:
        for name in ("train.csv", "new.csv", "test.csv"):
            assert (tmp_path / task / name).read_bytes() == (MODELS / task / name).read_bytes(), f"{task}/{name}"
        committed = json.loads((MODELS / task / "model.json").read_text(encoding="utf-8"))
        if f"tags/v{catboost.__version__}" not in committed["model_info"]["catboost_version_info"]:
            continue  # another CatBoost version may train other trees; the data must still match
        if sys.platform != "linux" or platform.machine().lower() != "x86_64":
            continue  # CatBoost on ARM64 and on Windows rounds some leaf values differently (in the last digits)
        assert model_without_run_info(tmp_path / task / "model.json") == model_without_run_info(
            MODELS / task / "model.json"), task
        assert (tmp_path / task / "expected.csv").read_bytes() == (MODELS / task / "expected.csv").read_bytes()


def test_python_serving():
    assert "7. saved" in python("01-python-serving/predict.py")


@pytest.mark.skipif(shutil.which("cmake") is None, reason="needs CMake")
def test_cpp_serving(tmp_path):
    """Install boxwood from build/release, build the example against it with find_package (with the generator and
    the compiler of build/release), run it."""
    prefix, build = tmp_path / "prefix", tmp_path / "build"
    run("cmake", "--install", BUILD, "--prefix", prefix)
    cache = dict(line.split("=", 1) for line in (BUILD / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
                 if "=" in line and not line.startswith(("//", "#")))
    settings = {key.split(":")[0]: value for key, value in cache.items()}
    run("cmake", "-S", EXAMPLES / "02-cpp-serving", "-B", build, "-G", settings["CMAKE_GENERATOR"],
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DCMAKE_CXX_COMPILER={settings['CMAKE_CXX_COMPILER']}",
        *([f"-DCMAKE_MAKE_PROGRAM={settings['CMAKE_MAKE_PROGRAM']}"] if "CMAKE_MAKE_PROGRAM" in settings else []))
    run("cmake", "--build", build)
    assert "predicts the same: yes" in run(build / "main", MODELS / "binary")


def test_refinement():
    assert "window 10" in python("03-refinement/refine.py")


def test_benchmark():
    assert "### categorical" in python("05-benchmark/benchmark.py", "--quick")


def test_gpu():
    """Without the CUDA backend the example says so and stops."""
    out = python("06-gpu/gpu.py")
    assert ("5. the saved GPU refit" in out) if "cuda" in bw.backends() else ("no CUDA backend" in out)


@pytest.mark.skipif(shutil.which("pio") is None, reason="needs PlatformIO (pio)")
def test_esp32():
    """Cross-build the firmware; run it in QEMU if Espressif's qemu-system-xtensa is on PATH."""
    python("04-esp32/prepare.py")
    run("pio", "run", "-d", EXAMPLES / "04-esp32", "-j", "8", timeout=1800)
    if shutil.which("qemu-system-xtensa") is None:
        pytest.skip("built the firmware; running it needs Espressif's qemu-system-xtensa on PATH")
    assert "PASS" in python("04-esp32/run_qemu.py")
