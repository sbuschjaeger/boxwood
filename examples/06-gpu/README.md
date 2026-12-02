# 06: Predict and refit on a GPU

[`gpu.py`](gpu.py) runs the binary model on a CUDA GPU with `set_backend("cuda")`: it checks that the GPU predicts
the same bits as the CPU, times both, and refits the model on the GPU.

```bash
python examples/06-gpu/gpu.py
```

It needs boxwood built with the CUDA backend and a CUDA GPU; without them it says so and stops. The how-to guide
[Run on a GPU](../../docs/site/how-to/gpu.md) explains how to build it and when the GPU pays off.
