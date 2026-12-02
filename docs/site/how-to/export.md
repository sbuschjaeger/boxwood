# Export to scikit-learn

`to_sklearn()` turns an ensemble into a scikit-learn gradient boosting model with the same margins. Use it to
hand a model, refitted or pruned with boxwood, to a tool that reads scikit-learn models: Treelite and tl2cgen
(compiled C code), Hummingbird (PyTorch, ONNX), or scikit-learn itself. It needs scikit-learn
(`pip install scikit-learn`).

```python
import boxwood as bw

model = bw.ObliviousTreeEnsemble.from_catboost(catboost_model)
model.fit(X_new, y_new, X_hold, y_hold)          # optional: refit, prune, int8 leaves
gb = model.to_sklearn()                          # GradientBoostingRegressor or GradientBoostingClassifier

gb.decision_function(X)                          # == model.predict_margin(X) (a regressor: gb.predict)
gb.predict_proba(X)                              # == model.predict(X) for a classifier
```

## What it builds

- **The trees:** an oblivious tree of depth \(d\) becomes a complete binary decision tree of depth \(d\). The
  nodes of level \(l\) test the split of level \(l\) with scikit-learn's rule `x <= threshold` to the left, so an
  observation reaches the leaf whose index boxwood computes. The thresholds are boxwood's float32 borders, and
  scikit-learn compares its input as float32 too, so every observation takes the same path.
- **The model:** a `GradientBoostingRegressor` or `GradientBoostingClassifier` with learning rate 1 and a zero
  start, the bias added to the leaves of the first tree. A classifier with \(K\) classes has \(K\) trees per
  stage, a binary one one; the classes are `0 .. K - 1`.
- **The values:** the leaf values as boxwood stores them (int8 leaves dequantized). The raw prediction equals
  `predict_margin` up to float64 rounding (scikit-learn adds the bias with the first tree, boxwood before it);
  the tests require \(10^{-12}\).
- **Node counts:** `to_sklearn(X)` stores in every node how many observations of `X` reach it (plus one per leaf
  below, so no count is 0). Tools that lay out generated code by branch probability read them; without `X`
  every leaf counts one.

## Limits

- **Numeric features only.** One-hot and CTR splits test boxwood's codes of the categorical values, which a
  scikit-learn tree cannot compute; `to_sklearn` raises `ValueError` for such a model.
- **Missing values.** Each exported tree sends NaN the way boxwood does (`missing_go_to_left`), but
  scikit-learn's gradient boosting models reject NaN in their input. Predict without missing values there, or
  use the trees (`gb.estimators_`) directly.
