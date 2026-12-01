# Fast inference

boxwood picks the fastest prediction code for the CPU at run time. This tutorial shows the knobs: the backend,
threads, int8 leaves, single observations, and how to pass the input. The code is from
[`examples/01-python-serving/speed.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/01-python-serving),
on the regression model and 50,000 observations. The times below are from one run on a shared x86-64 machine
with AVX2; they depend on the machine and are not checked by the tests (the bits are).

## A model to time

```python
--8<-- "examples/01-python-serving/speed.py:timer"

--8<-- "examples/01-python-serving/speed.py:setup"
```

```text
CatBoost 11.0 ms
boxwood  4.8 ms
```

## Backends

`bw.backends()` lists the backends this CPU can run, fastest first: `"avx512_vbmi"` (AVX-512 with VBMI and VNNI,
faster int8), `"avx512"` (AVX-512 F, BW and VL), `"avx2"`, `"neon"` on 64-bit ARM (int8 leaves), and `"scalar"`
(plain C++, always there). The default is the first one. All backends give **bit-identical** results, so
switching is only a matter of speed:

```python
--8<-- "examples/01-python-serving/speed.py:backends"
```

```text
avx2         4.8 ms
scalar       10.6 ms
```

## Threads

Prediction runs on one thread by default. `set_threads(n)` splits the observations into ranges of
256-observation blocks, one range per thread (`0` = one thread per hardware thread). The result does not depend on
the number of threads. The threads are started once, by `set_threads`, and wait between calls, so a call does not
pay for starting them.

```python
--8<-- "examples/01-python-serving/speed.py:threads"
```

```text
4 threads    3.0 ms
```

Four threads do not make this call four times faster: with categorical features, part of each call is the
conversion of the category strings in Python (each distinct value is converted and hashed once per call), which
runs on one thread. Inputs of fewer than 1,024 observations per thread use fewer threads, because handing a small
range to another thread costs more than it saves.

## Int8 leaves

`set_leaf_type("int8")` stores every leaf value as one byte plus one step per tree. The steps of a block of 64
trees are powers of two apart, so the leaves of a block add up as exact integers; this is the fastest leaf type
and a quarter of the leaf memory. The margins move by at most half the sum of the steps (see
[Numerics and int8 leaves](../explanations/numerics.md)):

```python
--8<-- "examples/01-python-serving/speed.py:int8"
```

```text
int8 leaves  3.9 ms
largest change of a margin 0.019
```

The int8 leaves are part of the saved model. `set_leaf_type("float32")` turns them back into floats (the
dequantized values, not the original ones).

## Single observations

A call has a fixed cost of a few microseconds; after that the observations are processed in groups of 32 (AVX2)
or 64 (AVX-512). A batch that does not fill its last group is padded, so 100 observations cost about as much as
128.

```python
--8<-- "examples/01-python-serving/speed.py:single"
```

```text
one row: CatBoost 130 µs, boxwood 13 µs
```

Most of boxwood's 13 µs is Python: from C++ the same prediction takes about half a microsecond (see
[Use boxwood from C++](../how-to/cpp.md)).

## Pass the input without a copy

A C-contiguous `float32` numpy array of a numeric-only model goes to the C++ core without a copy. Other inputs
(float64, a DataFrame, a column subset) are converted to one first, which costs time proportional to the input.
Categorical columns are passed as strings. From 256 observations on, boxwood converts each distinct value once per
call; a smaller batch (a DataFrame or a numpy object array) is converted as one block, which skips a fixed cost
per column (see [Encoding CatBoost's features](../explanations/encoding.md)).

The measured speedups over CatBoost for many scenarios are in [Performance](../reference/performance.md).
