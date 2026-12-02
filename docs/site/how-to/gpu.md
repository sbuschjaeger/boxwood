# Run on a GPU

boxwood has a CUDA backend. With `set_backend("cuda")` the GPU encodes the features (numeric borders, one-hot
values, CTR tables) and evaluates the trees of `predict`, `predict_margin` and `leaf_index`, and runs the passes
over the observations of `fit`, `prune` and `update`. The CPU only turns the categorical values into their 32-bit
hashes, with as many threads as `set_threads` gives it; a model without categorical features needs no CPU work
besides the copies.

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
   avx2, 1 thread   200,000 observations   17.1 ms, one observation    12 µs
   avx2, 8 threads  200,000 observations   10.8 ms, one observation    13 µs
   cuda, 8 threads  200,000 observations    7.6 ms, one observation    43 µs
4. refit on the GPU: penalty 0.1 (CPU: 0.1), holdout loss 0.394401, 3e-16 from the CPU's
5. the saved GPU refit, loaded on the CPU, predicts the same: True
```

The example model is small: 100 trees and two string features. Most of a call is turning the strings into
categories and encoding them on the CPU, so the GPU barely helps. The GPU's share of the work grows with the number of trees and
observations; measure your own model before you choose the backend.

## Data on the GPU

For a model without categorical features, `X` can be a CuPy array or a PyTorch tensor on the GPU, float32. It goes
to the kernels without a copy to the host and back (a column order other than the model's, or a non-contiguous
array, is copied on the GPU first). `fit`, `prune` and `update` take it too; `y` and the weights stay NumPy arrays.

```python
import cupy as cp

model.set_backend("cuda")
margin = model.predict_margin(cp.asarray(X))  # a NumPy array, as for host input
```

From C++, set `Batch::numeric_on_device = true` and point `Batch::numeric` at device memory.

## Speed

A model of 1,000 trees of depth 6 on 20 numeric features, on an RTX 4090 and an i9-13900K:

| Observations | CPU (AVX2), 8 threads | GPU, input in host memory | GPU, input in GPU memory |
|---:|---:|---:|---:|
| 1 | 0.004 ms | 0.09 ms | 0.10 ms |
| 1,000 | 0.42 ms | 0.13 ms | 0.12 ms |
| 50,000 | 2.8 ms | 1.00 ms | 0.73 ms |
| 1,000,000 | 52.6 ms | 12.6 ms | 7.9 ms |

For a single observation or a few, the CPU is faster: a GPU call has a fixed cost of tens of microseconds (the
copies, the kernel launches). Below 8,192 observations a warp of 32 GPU threads evaluates the trees of one
observation, 32 at a time; larger batches take one thread per observation.

With categorical features the GPU looks up the CTR tables too. A model of 1,000 trees on 10 numeric and 4
categorical features (CTR combinations included) took 34 ms for 1,000,000 observations on the GPU, with one or
eight CPU threads, and 225 ms on 8 CPU threads. From a DataFrame, Python first finds the distinct values of the
string columns, which took 89 ms here; with columns of pandas' `category` dtype it took 14 ms (see
[Serve a model from Python](../tutorials/serve-python.md#4-speed)).

A fit runs every TreeNewton sweep on the GPU and waits for it once per sweep. Ten sweeps over 300 trees of depth
6 (the CPU fit runs on one core):

| Observations | Regression, CPU | Regression, GPU | Binary, CPU | Binary, GPU |
|---:|---:|---:|---:|---:|
| 2,000 | 0.034 s | 0.063 s | 0.082 s | 0.076 s |
| 20,000 | 0.31 s | 0.074 s | 0.86 s | 0.091 s |
| 500,000 | 12.0 s | 0.41 s | 26.0 s | 0.60 s |

Each tree's step is a short chain of GPU kernels that wait for each other, a few microseconds each, so a fit on
a few thousand observations is as fast or faster on the CPU. The other optimizers and pruning run every pass over
the observations on the GPU; on 500,000 observations (binary, 20 iterations) Adam took 0.57 s instead of 8.7 s,
gradient descent 1.04 s instead of 16.8 s, and pruning to 900 splits 0.39 s instead of 7.2 s.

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

- **Input:** the same arrays and DataFrames as for the CPU, or (numeric models) arrays in GPU memory. The numeric
  rows go to the GPU as float32, the categorical values as their 32-bit hashes.
- **Memory:** a prediction works through the batch in chunks of up to 2^20 observations and about 64 MB. A fit keeps on the GPU the
  leaf index of every observation in every tree (one byte each) and six float64 values per observation and output.
- **Threads:** each host thread has its own CUDA stream, so fits on several threads (`n_jobs` of `fit`) run side by
  side; the results are those of one thread.
- **One GPU:** boxwood uses the current CUDA device (device 0 unless `CUDA_VISIBLE_DEVICES` says otherwise).
- **Not saved:** the backend is not part of `to_bytes()` or pickle; a loaded model starts on the best CPU backend.
