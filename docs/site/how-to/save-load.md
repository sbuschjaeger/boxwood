# Save and load a model

`to_bytes` serializes the model; `from_bytes` loads it, in Python or in C++. An `ObliviousTreeEnsemble` also
pickles (and works with joblib), with the state of its last fit. The code is from
[`examples/01-python-serving/predict.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/01-python-serving):

```python
--8<-- "examples/01-python-serving/predict.py:save"
```

The bytes hold the model: the encoder (borders, categories, CTR tables), the trees, the leaves (float32 or int8)
and the bias. Floats are copied raw, so a round trip is bit-exact; the example models take 17 to 43 kB, against
270 to 470 kB of CatBoost JSON. `from_bytes` checks every count and index and raises `ValueError` for damaged,
truncated or foreign bytes. The format is described in [Serialized format](../reference/format.md).

The state of the last fit (`lambda_`, `sigma_` and the optimizer with Adam's moments, which `update` continues
with) is not part of the bytes; pickle keeps it. To continue updating a model after loading it from bytes, pass
`lam` and `sigma` to `update`.

The backend and thread count are not saved; a loaded model uses the best backend and one thread.

boxwood does not write CatBoost model files (there is no exporter yet).
