# Python API

Generated from the docstrings of the `boxwood` package. Everything listed here is importable from `boxwood`
directly (`import boxwood as bw; bw.ObliviousTreeEnsemble`).

## `ObliviousTreeEnsemble`

::: boxwood.ensemble.ObliviousTreeEnsemble

## Optimizers

`boxwood.TreeNewton()`, `boxwood.GradientDescent()`, `boxwood.Adam()`
:   The optimizers of the C++ core, for `optimizer=` of `fit`, `prune` and `update` (the names `"tree_newton"`,
    `"gradient_descent"` and `"adam"` work as well). `GradientDescent` and `Adam` have a `learning_rate`
    (defaults 1.0 and 0.01); `Adam` also its state `t`, `m` and `v`.

## Helpers

::: boxwood.ensemble.category_strings

::: boxwood.ensemble.categorical_columns

::: boxwood.export.to_sklearn

## Module functions

`boxwood.backends() -> list[str]`
:   The names of the backends available here: the CPU backends fastest first, some of `"avx512_vbmi"`,
    `"avx512"`, `"avx2"` (x86-64) or `"neon"` (64-bit ARM), and always `"scalar"`; then `"cuda"` if boxwood was
    built with CUDA and there is a CUDA device ([Run on a GPU](../how-to/gpu.md)). The first is the default;
    `"cuda"` never is.

`boxwood.bit_exact() -> bool`
:   `True` unless boxwood was built with `BOXWOOD_FMA=ON`. Then the compiler may fuse multiply-adds, and results
    can differ in the last bits between platforms. See
    [Fused multiply-add](../explanations/numerics.md#fused-multiply-add).

`boxwood.Error`
:   The exception type of the C++ core; it is raised as a `ValueError` subclass for invalid input, models and
    bytes.
