# Import a CatBoost model and predict

This tutorial imports the three example models, checks that boxwood gives CatBoost's margins, and looks inside
an imported model. The code is from
[`examples/01-python-serving/predict.py`](https://github.com/sbuschjaeger/boxwood/tree/main/examples/01-python-serving).

## Train and export

boxwood imports what CatBoost trains with its default oblivious trees (of depth at most 8). The example models
were trained like this, on a DataFrame with the numeric columns first and the categorical ones as strings:

```python
--8<-- "examples/00-prerequisites/train_models.py:train"
```

With a categorical feature, pass the training pool to `save_model`: the JSON then holds CatBoost's hash table of
the categories, which the CTR features need.

## Import

`from_catboost_json` reads the JSON text; `from_catboost` takes a CatBoost model in memory (it saves the model as
JSON and imports that). Both give the same ensemble:

```python
--8<-- "examples/01-python-serving/predict.py:import"
```

## Predict

`predict_margin` returns the raw margin (CatBoost's `RawFormulaVal`), `predict` the output of the task: the
margin for regression, the sigmoid for binary, the softmax for multiclass. Both return float64 arrays of shape
`(n, n_outputs)`.

```python
--8<-- "examples/01-python-serving/predict.py:predict"
```

The script prints, per model:

```text
regression 100 trees, 6 numeric + 2 categorical features, 1 output(s): bit-exact on 206 rows, CatBoost 4.5e-08, ...
binary     100 trees, 6 numeric + 2 categorical features, 1 output(s): bit-exact on 206 rows, CatBoost 2.8e-08, ...
multiclass 100 trees, 6 numeric + 2 categorical features, 3 output(s): bit-exact on 206 rows, CatBoost 2.6e-08, ...
```

The margins differ from CatBoost's by a few 1e-8, relative: CatBoost keeps its leaf values in float64, boxwood
rounds them to float32 at the import. Everything else is the same computation, including the 206 test rows with
a missing value, an infinite one, a value exactly at a border and two categories the model has never seen.
"bit-exact" means the margins have exactly the bits of `expected.csv`, which boxwood wrote when the models were
made: a change of boxwood that moved one bit of one margin would fail the example.

X is a pandas DataFrame or a 2-D numpy array with all columns of the model in CatBoost's order. Numeric missing
values are NaN; categorical values are strings, or integers and floats, which become strings as in CatBoost (the
integer 3 is the category "3"). How boxwood encodes CatBoost's features is in
[Encoding CatBoost's features](../explanations/encoding.md).

## Look inside

`info()` describes the ensemble, `splits()` lists the split of every level of every tree as
`(source, index, kind, arg)`, and `leaf_index` gives the leaf each observation lands in, in every tree:

```python
--8<-- "examples/01-python-serving/predict.py:inside"
```

```text
binary 100 488 1
[0, 1, 2, 3, 4, 5] [6, 7]
[('numeric', 0, 'gt', 43), ('numeric', 0, 'gt', 21), ('numeric', 5, 'gt', 16), ('numeric', 1, 'gt', 22), ('numeric', 5, 'gt', 7)]
Counter({'numeric': 390, 'ctr': 62, 'onehot': 36})
(206, 100) 31
```

Every tree is oblivious: all nodes of one level share one split, so a tree of depth 5 has 32 leaves and an
observation's leaf index has one bit per level. A numeric split is true when the value is above the border with
index `arg` of that feature; a CTR split compares the bucket of a CTR value the same way; a one-hot split
(`"eq"`) tests for one category. The 488 splits of the binary model are mostly numeric, 62 test a CTR feature
(of `city`, or of `city` combined with `color` or a numeric border) and 36 test one color.

Next: [Refit the leaf values](refit-leaves.md).
