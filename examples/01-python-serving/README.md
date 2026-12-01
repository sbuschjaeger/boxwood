# 01: Serve a model from Python

[`predict.py`](predict.py) walks through serving a CatBoost model with boxwood, in seven steps:

1. import the model;
2. predict;
3. compare with CatBoost;
4. time it against CatBoost;
5. try the backends and threads;
6. shrink the model with int8 leaves;
7. save it as bytes.

```bash
python examples/01-python-serving/predict.py
```

The tutorial [Serve a model from Python](../../docs/site/tutorials/serve-python.md) explains every step.
