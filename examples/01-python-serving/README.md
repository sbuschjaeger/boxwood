# 01 — Serve a model from Python

[`predict.py`](predict.py) imports each of the three models from its CatBoost JSON and predicts the
test observations:

```bash
python examples/01-python-serving/predict.py
```

```text
boxwood backends on this CPU: avx2, scalar
regression 100 trees, 6 numeric + 2 categorical features, 1 output(s): bit-exact on 206 rows, CatBoost 4.5e-08, 16 KiB (int8 8 KiB, 1.4e-02)
binary     100 trees, 6 numeric + 2 categorical features, 1 output(s): bit-exact on 206 rows, CatBoost 2.8e-08, 16 KiB (int8 8 KiB, 9.2e-03)
multiclass 100 trees, 6 numeric + 2 categorical features, 3 output(s): bit-exact on 206 rows, CatBoost 2.6e-08, 42 KiB (int8 14 KiB, 1.3e-02)
...
all checks passed
```

On the way it checks what a deployment relies on: the margins have exactly the bits of
`expected.csv`; they differ from CatBoost's own only by the float32 rounding of the leaves (a few
1e-8 here); every backend and every number of threads gives the same bits; a model saved with
`to_bytes` (or pickled) and loaded again predicts the same; int8 leaves halve the model or better and
move a margin by about 1e-2. At the end it looks inside the binary model: its shape, the splits of a
tree, the leaf of every observation. The tutorial
[Import a CatBoost model and predict](../../docs/site/tutorials/import-and-predict.md) walks through it.

[`speed.py`](speed.py) times prediction on 50,000 observations: CatBoost against boxwood, every
backend, four threads, int8 leaves and a single row. It checks that all of them return the same bits
(int8: a bounded change) and only prints the times, which depend on the machine; see the tutorial
[Fast inference](../../docs/site/tutorials/fast-inference.md). One row takes about 13 µs from Python,
mostly Python: the same prediction takes about half a microsecond from C++ ([02](../02-cpp-serving/)).

[`server.py`](server.py) serves a model over HTTP with the standard library: one ensemble, loaded
once and shared by the request threads.

```bash
python examples/01-python-serving/server.py --task binary --port 8000
curl -s localhost:8000/predict -d '{"rows": [{"x0": 0.5, "x1": -1, "x2": 0, "x3": 1, "x4": 2,
                                              "x5": null, "color": "red", "city": "city_03"}]}'
```

`server.py --self-test` starts it on a free port, posts the test observations of each model and
compares the answers with a direct `predict`.
