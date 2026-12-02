# Serve a model from Python

This tutorial goes through
[`examples/01-python-serving/predict.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/01-python-serving)
step by step. The script imports the example binary classifier from CatBoost and predicts with it. It then
compares the result and the speed with CatBoost, and saves the model. Run it from the repository root:

```bash
python examples/01-python-serving/predict.py
```

## The script

```python
--8<-- "examples/01-python-serving/predict.py"
```

On a shared x86-64 machine with AVX2 it printed this. The times depend on the machine:

```text
1. imported a binary model: 100 trees, 6 numeric and 2 categorical features
2. predicted 206 observations; the first three probabilities: [0.295 0.167 0.62 ]
3. largest difference to CatBoost's margins: 4.6e-08
4. 50,000 observations: CatBoost 10.8 ms, boxwood 4.8 ms
   one observation:       CatBoost 62 µs, boxwood 13 µs
5. 50,000 observations per backend and with more threads:
   avx2         4.8 ms
   scalar       10.4 ms
   4 threads    3.0 ms
6. int8 leaves: 3.9 ms, 8 KiB instead of 16 KiB, largest change of a margin 0.009
7. saved 16 KiB; the loaded model predicts the same: True
```

## 1. Import

boxwood imports what CatBoost trains with its default oblivious trees, of depth at most 8. You can import in two
ways, and both give the same ensemble:

- `from_catboost_json(text)` reads the JSON text of `save_model(path, format="json")`.
- `from_catboost(model)` takes a CatBoost model in memory.

Models combined with `catboost.sum_models` import the same way.

If the model has a categorical feature, pass the training pool to `save_model`
(`model.save_model(path, format="json", pool=train_pool)`). The JSON then holds CatBoost's hash table of the
categories, which the CTR features need. `info()` describes the imported model: its task, numbers of trees,
features and outputs, and which column of the input is which feature.

## 2. Predict

The input is a pandas DataFrame or a 2-D numpy array with all columns of the model, in CatBoost's order:

- **Numeric values:** NaN marks a missing value.
- **Categorical values:** strings. Integers and floats become strings as in CatBoost: the integer 3 is the
  category `"3"`.

How boxwood encodes CatBoost's features is in [Encoding CatBoost's features](../explanations/encoding.md).

The two prediction functions return float64 arrays of shape `(n, n_outputs)`:

- `predict_margin` returns the raw margin, which CatBoost calls `RawFormulaVal`: the bias plus the sum of the
  leaves.
- `predict` returns the output of the task: the margin for regression, the sigmoid for binary and the softmax
  for multiclass.

`test.csv` includes edge cases: missing and infinite values, a value exactly at a split border, and categories
the model has never seen.

## 3. Compare with CatBoost

The margins differ from CatBoost's by a few 1e-8, because CatBoost keeps its leaf values in float64 and boxwood
rounds them to float32 at the import. Everything else is the same computation. The tests compare these margins
bit for bit with the committed reference `expected.csv` on every system and compiler of the CI.

## 4. Speed

A call has a fixed cost of a few microseconds. After that, boxwood processes the observations in groups of 32
(AVX2) or 64 (AVX-512); a batch that doesn't fill its last group is padded, so 100 observations cost about as much
as 128. Most of the 13 µs for one observation is Python: from C++ the same prediction takes about half a
microsecond (see [Use boxwood from C++](../how-to/cpp.md)).

A C-contiguous `float32` numpy array of a numeric-only model goes to the C++ core without a copy. Other inputs
(float64, a DataFrame, a column subset) are converted first, which costs time proportional to the input.
Categorical columns are passed as strings. From 256 observations on, boxwood converts each distinct value once
per call: it finds the distinct values of a column with `pandas.factorize`, about 20 ms per column of a million
Python strings. How fast that is depends on how pandas stores the column. For 1,000,000 observations with 10
numeric and 4 categorical columns, the conversion of the frame took:

| Categorical columns as | Conversion |
|---|---:|
| `category` dtype | 14 ms |
| `string[pyarrow]`, `set_threads(4)` | 30 ms |
| `string[pyarrow]` | 56 ms |
| Python strings (`object` dtype) | 88 ms |

- **`category`** columns are dictionary-encoded already, so their codes go to the core without a pass over the
  values. If the data is categorical anyway, keep it as `category` columns (`df[col].astype("category")`, or
  `dtype="category"` in `read_csv`).
- **`string[pyarrow]`** columns (`pd.ArrowDtype` too) are factorized by pyarrow, which needs no Python objects and
  releases the GIL: with `set_threads(n)`, up to `n` such columns are converted side by side.

## 5. Backends and threads

`bw.backends()` lists the backends this CPU can run, fastest first:

| Backend | Runs on |
|---|---|
| `"avx512_vbmi"` | AVX-512 with VBMI and VNNI (faster int8) |
| `"avx512"` | AVX-512 F, BW and VL |
| `"avx2"` | AVX2 |
| `"neon"` | 64-bit ARM (int8 leaves) |
| `"scalar"` | plain C++, every CPU |

The default is the first backend in the list. All backends give **bit-identical** results, so switching between
them only changes the speed. See [Numerics and int8 leaves](../explanations/numerics.md).

Prediction runs on one thread by default. `set_threads(n)` splits the observations into ranges, one per thread;
`n = 0` means one thread per hardware thread.

- The result doesn't depend on the number of threads.
- The threads start once, in `set_threads`, and wait between calls.
- A call with fewer than 1,024 observations per thread uses fewer threads.
- With categorical features, part of each call is converting the strings in Python, which runs on one thread. So
  4 threads are not 4 times faster.

## 6. int8 leaves

With `leaf_type="int8"` (or `set_leaf_type("int8")` on a loaded model), every leaf value is stored as one byte,
plus one step per tree. The steps of a block of 64 trees are powers of two apart, so the leaves of a block add up
as exact integers. This is the fastest leaf type and needs a quarter of the leaf memory. The margins move by at
most half the sum of the steps. The int8 leaves are part of the saved model.

## 7. Save and load

`to_bytes()` holds everything a prediction needs: the feature encoding, the trees, the leaves and the bias.
`from_bytes()` loads it with no CatBoost and no JSON parser, in Python or C++. The floats are copied as they are,
so the loaded model predicts the same bits. See [Save and load a model](../how-to/save-load.md) and
[Serialized format](../reference/format.md).

The measured speedups over CatBoost for larger models are in [Performance](../reference/performance.md).

Next: [Refine a model to new data](refine.md).
