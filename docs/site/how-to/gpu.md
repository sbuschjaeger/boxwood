# Run on a GPU

boxwood has a CUDA backend. With `set_backend("cuda")` the GPU evaluates the trees of `predict`, `predict_margin`
and `leaf_index`, and runs the passes over the observations of `fit`, `prune` and `update`. The CPU still reads
the input and encodes the features (numeric borders, one-hot values, CTR tables), with the encoder of the best CPU
backend and as many threads as `set_threads` gives it.

## Build with CUDA

The backend needs the CUDA toolkit (`nvcc`) at build time and a CUDA GPU with its driver at run time. It is off by
default; turn it on with the CMake option `BOXWOOD_CUDA`:

```bash
cmake --preset cuda                  # build/cuda: Release, BOXWOOD_CUDA=ON, the Python module
cmake --build build/cuda -j8
export PYTHONPATH=$PWD/build/cuda/python
```

or, for the Python package:

```bash
python -m pip install . -C cmake.define.BOXWOOD_CUDA=ON
```

- **Compiler:** CMake finds `nvcc` on `PATH` or in the usual places. Point it elsewhere with
  `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`.
- **GPU architectures:** by default boxwood compiles for the GPU of the build machine (`native`). For other GPUs,
  set `-DCMAKE_CUDA_ARCHITECTURES`, for example `"75;80;86;89;90"`. A machine without a GPU needs this setting to
  build at all.
- **Run time:** the CUDA runtime is linked statically, so the library and the Python module need only the GPU
  driver, no CUDA libraries.

!!! tip "The toolkit from pip"
    The toolkit is also on PyPI: `pip install nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-nvvm` with the same
    version for all three (for example `==13.2.78` for nvcc and nvvm), then
    `-DCMAKE_CUDA_COMPILER=<site-packages>/nvidia/cu13/bin/nvcc`. Without the pin, pip may install a newer
    `nvidia-nvvm`, whose PTX the older `ptxas` refuses ("Unsupported .version").

`bw.backends()` lists `"cuda"` after the CPU backends when the build has it and the machine has a CUDA device. It
is never the default, because a GPU call has a fixed cost that a small batch doesn't pay back.

## The example

[`examples/06-gpu/gpu.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/06-gpu) predicts with the
example binary model on the CPU and on the GPU, times both, and refits the model on the GPU:

```python
--8<-- "examples/06-gpu/gpu.py"
```

On a machine with an RTX 4090 and an x86-64 CPU with AVX2 it printed:

```text
1. backends: ['avx2', 'scalar', 'cuda']
2. 206 observations, the GPU's margins equal the CPU's: True
3. time per call:
   avx2, 1 thread   200,000 observations   18.5 ms, one observation    12 µs
   avx2, 8 threads  200,000 observations   12.0 ms, one observation    12 µs
   cuda, 8 threads  200,000 observations   10.9 ms, one observation    62 µs
4. refit on the GPU: penalty 0.1 (CPU: 0.1), holdout loss 0.394401, 3e-16 from the CPU's
5. the saved GPU refit, loaded on the CPU, predicts the same: True
```

The example model is small: 100 trees and two string features. Most of a call is reading the input and encoding
it on the CPU, so the GPU barely helps. The GPU's share of the work grows with the number of trees and
observations; measure your own model before you choose the backend.

## Numerics

- **Prediction** gives the same bits as every CPU backend: the GPU adds the same float32 leaf values to a float64
  margin in tree order (int8 leaves: the same exact integer block sums), with explicit round-to-nearest
  operations that the compiler can't fuse. The tests compare the GPU with the scalar backend bit for bit.
- **Fit, prune and update** compute the same quantities as on the CPU, but sum over the observations in a
  different order and use CUDA's `exp` and `log`. So the results differ from the CPU's in the last bits. On the
  test cases the losses, leaves and bias agreed within \(4 \cdot 10^{-16}\) relative, and the optimizers took the
  same steps; the tests require \(10^{-6}\).
- **Determinism:** every sum over the observations runs in an order fixed by their number alone, so a fit on the
  GPU gives the same bits on every run.

See [Numerics and int8 leaves](../explanations/numerics.md) for the CPU's rules.

## What to know

- **Input:** host memory, the same arrays and DataFrames as for the CPU. The features are encoded on the CPU and
  copied to the GPU as one byte per split feature and observation.
- **Memory:** a prediction works through the batch in chunks of up to 64 MB of codes. A fit keeps on the GPU the
  leaf index of every observation in every tree (one byte each) and six float64 values per observation and output.
- **Threads:** each host thread has its own CUDA stream, so fits on several threads (`n_jobs` of `fit`) run side by
  side; the results are those of one thread.
- **One GPU:** boxwood uses the current CUDA device (device 0 unless `CUDA_VISIBLE_DEVICES` says otherwise).
- **Not saved:** the backend is not part of `to_bytes()` or pickle; a loaded model starts on the best CPU backend.
