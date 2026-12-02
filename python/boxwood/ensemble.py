"""The user-facing ensemble class around the native core ``boxwood._boxwood``."""

import copy
import math
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from boxwood import _boxwood

OPTIMIZERS = {
    "tree_newton": _boxwood.TreeNewton,
    "gradient_descent": _boxwood.GradientDescent,
    "adam": _boxwood.Adam,
}
STRATEGIES = ("path", "early_stop", "fixed")
# The lambdas of the path, from strong to weak; it stops after PATH_PATIENCE lambdas in a row without a lower
# holdout loss.
PATH_LAMBDAS = (1e2, 1e1, 1.0, 1e-1, 1e-2, 1e-3, 1e-4)
PATH_PATIENCE = 2


def category_strings(values) -> list[str]:
    """Convert category values to the strings CatBoost and boxwood use.

    Args:
        values: An iterable of category values: strings, integers, floats or
            missing values.

    Returns:
        A list of strings: missing values (``None``, NaN, ``pandas.NA``)
        become ``"nan"``, everything else ``str(v)``, so the integer 3
        becomes "3".
    """
    # One numpy pass (str of every object) instead of a Python loop per value.
    arr = np.asarray(values, dtype=object)
    return np.where(pd.isna(arr), "nan", arr.astype(str)).tolist()


def _arrow_backed(values) -> bool:
    """Whether ``values`` is a pandas column stored by pyarrow (``string[pyarrow]``, ``pd.ArrowDtype``)."""
    if not isinstance(values, pd.Series):
        return False
    dtype = values.dtype
    arrow_dtype = getattr(pd, "ArrowDtype", None)
    return (arrow_dtype is not None and isinstance(dtype, arrow_dtype)) or (
        isinstance(dtype, pd.StringDtype) and str(dtype.storage).startswith("pyarrow"))


# From this many observations, the Arrow columns of a frame are factorized on threads (see set_threads).
_PARALLEL_FACTORIZE_FROM = 100_000


def _category_codes(values) -> "tuple[np.ndarray, list[str]]":
    """Dictionary-encode category values for the core.

    Args:
        values: An iterable of category values (see :func:`category_strings`).

    Returns:
        ``(codes, strings)``: a uint32 array with the index of every value in
        ``strings``, the distinct category strings. Each distinct value is
        converted (and hashed by the core) once.
    """
    if _arrow_backed(values):
        # An Arrow column holds values of one type, so factorize merges none of different types; pyarrow finds the
        # distinct values without Python objects (and without the GIL).
        codes, uniques = pd.factorize(values)  # missing values get the code -1
        strings = category_strings(uniques) + ["nan"]
        codes[codes < 0] = len(uniques)
        return codes.astype(np.uint32), strings
    if isinstance(getattr(values, "dtype", None), pd.CategoricalDtype):
        # A pandas categorical column is dictionary-encoded already: its codes and categories, without a pass over
        # the values. Its categories are distinct values, so they give distinct strings (see the mixed case below).
        categorical = values.array if isinstance(values, pd.Series) else values
        codes = np.asarray(categorical.codes, dtype=np.int64)  # missing values have the code -1
        strings = category_strings(categorical.categories) + ["nan"]
        codes[codes < 0] = len(categorical.categories)
        return codes.astype(np.uint32), strings
    arr = np.asarray(values, dtype=object)
    codes, uniques = pd.factorize(arr)  # missing values get the code -1
    # Values of different types can be equal (1 == True, 3 == 3.0), so factorize merges them, but they give
    # different strings: then the strings are encoded instead. Only values of different types can merge, so if the
    # distinct values are all strings, the values need no second look.
    if (pd.api.types.infer_dtype(uniques, skipna=True) != "string"
            and pd.api.types.infer_dtype(arr, skipna=True).startswith("mixed")):
        codes, uniques = pd.factorize(np.asarray(category_strings(arr)))
        return codes.astype(np.uint32), uniques.tolist()
    strings = category_strings(uniques) + ["nan"]
    codes[codes < 0] = len(uniques)
    return codes.astype(np.uint32), strings


# Below this many observations the categorical columns go to the core as they are: factorizing costs a fixed time
# per column that a small batch does not win back by hashing fewer distinct values.
_FACTORIZE_FROM = 256


def _identity_codes(block: np.ndarray) -> "list[tuple[np.ndarray, list[str]]]":
    """Encode every column of a 2-D object array as its own dictionary, with the codes 0..n-1.

    Args:
        block: The categorical columns, shape ``(n, n_categorical)``.

    Returns:
        One ``(codes, strings)`` pair per column, as :func:`_category_codes` gives them; the values of the whole
        block are converted to strings at once.
    """
    codes = np.arange(len(block), dtype=np.uint32)
    return [(codes, column) for column in category_strings(block.T)]  # a 2-D input gives one list per column


def _on_device(X) -> bool:
    """Whether ``X`` is an array in CUDA device memory (a CuPy array, a PyTorch tensor on the GPU)."""
    return not isinstance(X, (np.ndarray, pd.DataFrame)) and hasattr(X, "__cuda_array_interface__")


def categorical_columns(X: pd.DataFrame) -> list:
    """The columns of a frame that CatBoost and boxwood treat as categorical.

    Args:
        X: A pandas DataFrame.

    Returns:
        The labels of the columns that are not numeric, plus the bool
        columns (a boolean is a category for a tree model, not a number).
    """
    return [c for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]


def _as_weights(w) -> np.ndarray:
    """Per-observation weights as the C-contiguous float64 array the core reads (empty = all 1)."""
    return np.empty(0, dtype=np.float64) if w is None else np.ascontiguousarray(w, dtype=np.float64)


class ObliviousTreeEnsemble:
    """An oblivious tree ensemble imported from CatBoost, which predicts and can be refined to data.

    In an oblivious tree all nodes of one level share the same split, so a tree of
    depth ``d`` (0 to 8) has ``2**d`` leaves and an observation's leaf index has one bit per
    level. Build an ensemble with :meth:`from_catboost`, :meth:`from_catboost_json`
    or :meth:`from_bytes`; it is not meant to be constructed directly.

    Refinement keeps the splits: :meth:`fit` refits the leaf values and the bias, :meth:`prune` first cuts the trees
    to a budget, :meth:`update` adapts the leaves to new data batch by batch. Each changes the ensemble and returns
    it, with a report in ``fit_report_``, ``prune_report_`` or ``update_report_``. After a fit, ``lambda_``,
    ``sigma_`` and ``optimizer_`` (with Adam's state) are what :meth:`update` continues with; ``pickle`` keeps
    them, :meth:`to_bytes` holds the model only.
    """

    def __init__(self, inner: "_boxwood.Ensemble") -> None:
        """Wrap a native ensemble; prefer the ``from_*`` class methods.

        Args:
            inner: The native ensemble to wrap (copied into a native ``RefinableEnsemble`` if it is none).
        """
        self._set_inner(inner)

    def _set_inner(self, inner: "_boxwood.Ensemble") -> None:
        """Wrap ``inner`` and cache the column indices every prediction needs.

        Args:
            inner: The native ensemble to wrap.
        """
        if not isinstance(inner, _boxwood.RefinableEnsemble):
            inner = _boxwood.RefinableEnsemble(inner)
        self._inner = inner
        info = inner.info()
        # The columns never change after the import, so predict does not ask
        # the core for them on every call.
        self._num_idx, self._cat_idx = info["numeric_flat_index"], info["categorical_flat_index"]
        self._plain_numeric = not self._cat_idx and list(self._num_idx) == list(range(len(self._num_idx)))

    @classmethod
    def from_catboost(cls, model, leaf_type: str = "float32") -> "ObliviousTreeEnsemble":
        """Import a trained CatBoost model.

        Args:
            model: A trained ``catboost.CatBoost`` model with oblivious trees of
                depth at most 8. Numeric, one-hot and CTR features (including
                combinations) are supported.
            leaf_type: ``"float32"`` (CatBoost's leaves rounded to float32) or
                ``"int8"`` (quantized, see :meth:`set_leaf_type`).

        Returns:
            The imported ensemble.

        Raises:
            ValueError: If the model has a tree deeper than 8, a loss function
                boxwood does not know, more than 255 borders or one-hot values
                per feature, or an unknown ``leaf_type``.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.json"
            model.save_model(str(path), format="json")
            text = path.read_text(encoding="utf-8")
        return cls.from_catboost_json(text, leaf_type)

    @classmethod
    def from_catboost_json(cls, text: str, leaf_type: str = "float32") -> "ObliviousTreeEnsemble":
        """Import a CatBoost model given as JSON text.

        Args:
            text: The JSON written by ``CatBoost.save_model(format="json")``.
            leaf_type: ``"float32"`` or ``"int8"``, as in :meth:`from_catboost`.

        Returns:
            The imported ensemble.

        Raises:
            ValueError: If the JSON is malformed, a tree is deeper than 8, the
                loss function is unknown, a feature has more than 255 borders
                or one-hot values, a split does not match the feature data, or
                ``leaf_type`` is unknown.
        """
        ens = cls(_boxwood.Ensemble.from_catboost_json(text))
        if leaf_type != "float32":
            ens.set_leaf_type(leaf_type)
        return ens

    def _split_X(self, X) -> "tuple[np.ndarray, list[tuple[np.ndarray, list[str]]]]":
        """Split ``X`` into the numeric matrix and the categorical string columns.

        Args:
            X: A pandas DataFrame or a 2-D numpy array (numeric or object
                dtype) with all columns of the model, in the model's column
                order; ``info()["numeric_flat_index"]`` and
                ``info()["categorical_flat_index"]`` say which column is which.

        Returns:
            ``(numeric, categorical)``: a C-contiguous float32 array of shape
            ``(n, n_numeric)`` and, in the model's categorical order, one
            dictionary-encoded column per categorical feature (see
            :func:`_category_codes`; :func:`_identity_codes` below
            ``_FACTORIZE_FROM`` observations).

        Raises:
            ValueError: If ``X`` is not two-dimensional or its column count
                differs from ``n_numeric + n_categorical``.
        """
        # The common case first, with the fewest checks: a float32 C-contiguous array of a numeric model whose
        # columns are in the model's order goes to the core as it is.
        if (type(X) is np.ndarray and X.dtype == np.float32 and X.ndim == 2 and self._plain_numeric
                and X.shape[1] == len(self._num_idx) and X.flags.c_contiguous):
            return X, []
        num_idx, cat_idx = self._num_idx, self._cat_idx
        if _on_device(X):
            return self._device_X(X), []
        if not isinstance(X, pd.DataFrame):
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError(f"X must be 2-D, got {X.ndim} dimension(s)")
        n_cols = len(num_idx) + len(cat_idx)
        if X.shape[1] != n_cols:
            raise ValueError(f"X has {X.shape[1]} columns, the model has {n_cols}")
        small = bool(cat_idx) and len(X) < _FACTORIZE_FROM
        if small and isinstance(X, pd.DataFrame):
            # One conversion of the whole frame costs less than selecting its numeric and its categorical columns;
            # na_value turns pandas' missing values (pd.NA of nullable columns) into NaN.
            X = X.to_numpy(dtype=object, na_value=np.nan)
        if isinstance(X, pd.DataFrame):
            # na_value: older pandas cannot convert pd.NA of nullable columns to float.
            numeric, columns = X.iloc[:, num_idx].to_numpy(dtype=np.float32, na_value=np.nan), lambda c: X.iloc[:, c]
        else:
            # An all-numeric float32 array in C order goes to the core without a copy.
            numeric, columns = (X if not cat_idx else X[:, num_idx]), lambda c: X[:, c]
        if small:
            cats = _identity_codes(np.asarray(columns(cat_idx), dtype=object))
        else:
            cats = self._codes_of_columns([columns(c) for c in cat_idx])
        return np.ascontiguousarray(numeric, dtype=np.float32), cats

    def _device_X(self, X):
        """``X`` in CUDA device memory (a CuPy array or a PyTorch tensor) as the core takes it: float32, C-contiguous,
        with the model's numeric columns. The model must have no categorical features.

        Raises:
            ValueError: If the model has categorical features, or ``X`` is not 2-D, has the wrong number of columns or
                is not float32.
        """
        if self._cat_idx:
            raise ValueError("a model with categorical features needs X in host memory (a DataFrame or numpy array)")
        if len(X.shape) != 2:
            raise ValueError(f"X must be 2-D, got {len(X.shape)} dimension(s)")
        if X.shape[1] != len(self._num_idx):
            raise ValueError(f"X has {X.shape[1]} columns, the model has {len(self._num_idx)}")
        if not str(X.dtype).endswith("float32"):
            raise ValueError(f"X in device memory must be float32, got {X.dtype}")
        if list(self._num_idx) != list(range(len(self._num_idx))):
            X = X[:, list(self._num_idx)]
        is_contiguous = X.is_contiguous() if hasattr(X, "is_contiguous") else X.flags.c_contiguous
        return X if is_contiguous else X.copy() if hasattr(X, "flags") else X.contiguous()

    def _codes_of_columns(self, cols: list) -> list:
        """:func:`_category_codes` of every column. pyarrow factorizes without the GIL, so with more than one thread
        (see :meth:`set_threads`) large Arrow columns are factorized side by side; the result is the same."""
        threads = getattr(self, "_threads", 1) or os.cpu_count() or 1
        arrow = [c for c in cols if _arrow_backed(c)]
        if threads == 1 or len(arrow) < 2 or len(arrow[0]) < _PARALLEL_FACTORIZE_FROM:
            return [_category_codes(c) for c in cols]
        with ThreadPoolExecutor(min(threads, len(arrow))) as pool:
            done = dict(zip(map(id, arrow), pool.map(_category_codes, arrow)))
        return [done[id(c)] if id(c) in done else _category_codes(c) for c in cols]

    def predict(self, X) -> np.ndarray:
        """Predict the task output of every observation of ``X``.

        For a classifier this is the probability obtained from the margins
        (sigmoid for binary, softmax for multiclass); for regression it is the
        margin itself.

        Args:
            X: A pandas DataFrame or a 2-D numpy array (numeric or object
                dtype) with all columns of the model, in the model's column
                order; ``info()["numeric_flat_index"]`` and
                ``info()["categorical_flat_index"]`` say which column is which.
                Numeric missing values are NaN; categorical values are
                converted with :func:`category_strings`. Categorical columns
                of pandas' ``category`` dtype are the fastest input, then
                ``string[pyarrow]`` columns, then plain string columns.

        Returns:
            A float64 array of shape ``(n, K)`` with ``K = info()["n_outputs"]``.

        Raises:
            ValueError: If ``X`` is not 2-D or its column count differs from
                ``n_numeric + n_categorical``.
        """
        numeric, cats = self._split_X(X)
        return self._inner.predict(numeric, cats)

    def predict_margin(self, X) -> np.ndarray:
        """Predict the raw margin (``RawFormulaVal``) of every observation of ``X``.

        The margin is the bias plus the sum of the leaf values over all trees,
        before the task link.

        Args:
            X: A pandas DataFrame or a 2-D numpy array (numeric or object
                dtype) with all columns of the model, in the model's column
                order (see :meth:`predict`).

        Returns:
            A float64 array of shape ``(n, K)``.

        Raises:
            ValueError: If ``X`` is not 2-D or its column count differs from
                ``n_numeric + n_categorical``.
        """
        numeric, cats = self._split_X(X)
        return self._inner.predict_margin(numeric, cats)

    def leaf_index(self, X) -> np.ndarray:
        """The leaf each observation of ``X`` lands in, for every tree.

        Args:
            X: A pandas DataFrame or a 2-D numpy array (numeric or object
                dtype) with all columns of the model, in the model's column
                order (see :meth:`predict`).

        Returns:
            A uint8 array of shape ``(n, n_trees)``; entry ``(i, t)`` is the
            leaf index of observation ``i`` in tree ``t``.

        Raises:
            ValueError: If ``X`` is not 2-D or its column count differs from
                ``n_numeric + n_categorical``.
        """
        numeric, cats = self._split_X(X)
        return self._inner.leaf_index(numeric, cats)

    def _prepare_y(self, y) -> np.ndarray:
        """Convert ``y`` to the flat float64 layout the native fit expects.

        Args:
            y: The target. Regression and binary: a 1-D array of ``n`` values.
                Multiclass: integer labels ``0..K-1`` (one-hot encoded) or a
                2-D ``(n, K)`` array of probabilities.

        Returns:
            A flat C-contiguous float64 array of ``n * K`` values.

        Raises:
            ValueError: If a regression / binary target is not 1-D, or a
                multiclass label is outside ``0..K-1``.
        """
        info = self.info()
        K = info["n_outputs"]
        arr = np.asarray(y)
        if info["task"] in ("regression", "binary"):
            out = np.ascontiguousarray(arr, dtype=np.float64)
            if out.ndim != 1:
                raise ValueError(f"{info['task']} y must be 1-D, got {out.ndim} dimension(s)")
            return out
        if arr.ndim == 2:
            return np.ascontiguousarray(arr, dtype=np.float64).ravel()  # probabilities
        labels = arr.astype(np.int64)
        if labels.size and (labels.min() < 0 or labels.max() >= K):
            raise ValueError(f"multiclass labels must be in 0..{K - 1}")
        onehot = np.zeros((labels.size, K), dtype=np.float64)
        onehot[np.arange(labels.size), labels] = 1.0
        return onehot.ravel()

    def _data(self, X, y, weight):
        """``(numeric, categorical, y, weight)`` as the core reads them; all empty for ``X = None``."""
        if X is None:
            empty = _as_weights(None)
            cats = [_category_codes([]) for _ in self._cat_idx]
            return np.empty((0, 0), dtype=np.float32), cats, empty, empty
        numeric, cats = self._split_X(X)
        return numeric, cats, self._prepare_y(y), _as_weights(weight)

    @staticmethod
    def _optimizer(optimizer, learning_rate):
        """A fresh optimizer object.

        Args:
            optimizer: A name of ``OPTIMIZERS``, or a ``boxwood.TreeNewton``, ``boxwood.Adam`` or
                ``boxwood.GradientDescent`` (its learning rate is used, its state is not).
            learning_rate: The learning rate instead of the optimizer's; ``None`` keeps it.

        Raises:
            ValueError: If the optimizer name is unknown.
        """
        if isinstance(optimizer, str):
            if optimizer not in OPTIMIZERS:
                raise ValueError(f"unknown optimizer {optimizer!r}; use {', '.join(OPTIMIZERS)}")
            opt = OPTIMIZERS[optimizer]()
        else:
            opt = type(optimizer)()
            if hasattr(opt, "learning_rate"):
                opt.learning_rate = optimizer.learning_rate
        if learning_rate is not None and hasattr(opt, "learning_rate"):
            opt.learning_rate = learning_rate
        return opt

    @staticmethod
    def _check(X_holdout, y_holdout, strategy) -> None:
        """Check the settings before any data is read.

        Raises:
            ValueError: If the strategy is unknown or needs a holdout and there is none, or only one of
                ``X_holdout`` and ``y_holdout`` is given.
        """
        if (X_holdout is None) != (y_holdout is None):
            raise ValueError("give both X_holdout and y_holdout, or neither")
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; use {', '.join(STRATEGIES)}")
        if strategy != "fixed" and X_holdout is None:
            raise ValueError(f"the {strategy} strategy needs a holdout")

    def _refit(self, train, X_holdout, y_holdout, holdout_weight, strategy, lam, optimizer, max_iter, tol,
               patience, sigma, verbose, n_jobs) -> dict:
        """Run the fits of ``strategy`` and keep the best; returns the report.

        Every fit is one call of the core for one lambda, from the current ensemble and anchored at it, with a
        fresh copy of ``optimizer``. ``"path"`` runs ``PATH_LAMBDAS`` and stops after ``PATH_PATIENCE`` lambdas in
        a row without a lower holdout loss; ``"early_stop"`` runs ``lam`` keeping the best step by holdout loss;
        ``"fixed"`` runs ``lam``. With a holdout a fit is better only with a strictly lower holdout loss than the
        best so far, and if no fit beats the holdout loss of the start, the ensemble stays as it is (no gain).
        With ``n_jobs != 1`` the fits run on threads (the core releases the GIL): all lambdas are fit and then
        compared in the same order, so the result is the one of ``n_jobs = 1``.
        """
        hold = self._data(X_holdout, y_holdout, holdout_weight)
        has_holdout = X_holdout is not None
        lambdas = PATH_LAMBDAS if strategy == "path" else (lam,)
        best = first = None
        best_hold, no_improve, steps = math.inf, 0, []

        def fit_one(lam_i):
            model, opt = copy.copy(self._inner), self._optimizer(optimizer, None)
            return model, opt, model.fit(*train, *hold, opt, lam_i, max_iter, tol, strategy == "early_stop",
                                         patience, sigma)

        if n_jobs == 1 or len(lambdas) == 1:
            results = map(fit_one, lambdas)  # lazily: the path's stop rule skips the remaining lambdas
        else:
            with ThreadPoolExecutor(len(lambdas) if n_jobs == -1 else n_jobs) as pool:
                results = list(pool.map(fit_one, lambdas))
        for lam_i, (model, opt, r) in zip(lambdas, results):
            first = first or r
            hold_loss = r["holdout_loss"]
            steps.append({"lambda": lam_i, "objective": r["objective"], "holdout_loss": hold_loss,
                          "iterations": r["iterations"]})
            if verbose:
                print(f"boxwood fit: lambda {lam_i:.0e}, objective {r['objective']:.6g}, holdout loss "
                      f"{hold_loss:.6g}, {r['iterations']} iterations", file=sys.stderr)
            if best is None or not has_holdout or hold_loss < best_hold:
                best, best_hold, no_improve = (model, opt, r, lam_i), hold_loss, 0
            else:
                no_improve += 1
                if no_improve >= PATH_PATIENCE:
                    break

        hold_start = first["holdout_loss_start"]
        report = {"objective_start": first["objective_start"], "holdout_loss_start": hold_start, "path": steps,
                  "no_gain": has_holdout and not best_hold < hold_start, "trees_removed": 0}
        model, opt, r, self.lambda_ = best
        self.optimizer_, self.sigma_ = opt, r["sigma"]
        if report["no_gain"]:  # the start: J there is the start objective (the penalty is 0)
            report.update({"objective": first["objective_start"], "holdout_loss": hold_start, "iterations": 0,
                           "converged": True, "lambda": math.nan})
        else:
            self._inner = model
            report.update({"objective": r["objective"], "holdout_loss": best_hold, "iterations": r["iterations"],
                           "converged": r["converged"], "lambda": self.lambda_})
        report["splits_used"] = self._inner.info()["n_splits"]
        return report

    def fit(self, X, y, X_holdout=None, y_holdout=None, *, strategy: str = "path", lam: float | None = None,
            optimizer="tree_newton", learning_rate: float | None = None, sample_weight=None, holdout_weight=None,
            max_iter: int = 200, tol: float = 1e-3, patience: int = 10, sigma: float | None = None,
            verbose: bool = False, n_jobs: int = 1) -> "ObliviousTreeEnsemble":
        """Refit the leaf values and the bias, keeping the splits.

        Minimizes ``J(w, b) = mean weighted loss + (lam / 2) * ||w - a||^2`` where ``a`` is the leaf values
        before the call (the anchor) and the bias is not penalized. Everything is computed in float64 (regression
        on ``y / sigma``); the result is stored in the ensemble's leaf type. The features are read once per run
        of the core, to compute every observation's leaf index in every tree (``n * n_trees`` bytes), so ``X``
        can be a ``numpy.memmap`` (an all-numeric float32 C-order array is read in place, without a copy). For
        data that arrives over time, or does not fit even so, use :meth:`update` batch by batch.

        The strategy chooses the strength: ``"path"`` fits ``lam = 1e2, 1e1, ..., 1e-4`` (``PATH_LAMBDAS``),
        each from the current ensemble, keeps the best fit on the holdout and stops after two lambdas without
        improvement; ``"early_stop"`` runs once with ``lam`` and keeps the best step by holdout loss; ``"fixed"``
        runs once with ``lam``. With a holdout, a run that is not strictly better than the start keeps the start
        untouched (``no_gain``).

        Args:
            X: The training features (see :meth:`predict`).
            y: The training target (see :meth:`_prepare_y` for the per-task shape).
            X_holdout: Optional holdout features; required by ``"path"`` and ``"early_stop"``.
            y_holdout: The holdout target, same shape rules as ``y``.
            strategy: ``"path"`` (default), ``"early_stop"`` or ``"fixed"``.
            lam: The penalty strength; ``None`` means 1.0 for ``"fixed"`` and 1e-4 for ``"early_stop"``;
                ``"path"`` ignores it.
            optimizer: ``"tree_newton"``, ``"adam"`` or ``"gradient_descent"``, or a ``boxwood.TreeNewton``,
                ``boxwood.Adam`` or ``boxwood.GradientDescent`` (its learning rate is used, its state is not).
            learning_rate: The step size of Adam and gradient descent; ``None`` uses the optimizer's.
            sample_weight: Optional per-observation weights (``n`` values, non-negative).
            holdout_weight: Optional per-observation weights of the holdout.
            max_iter: Maximum number of steps per run.
            tol: Relative objective drop that counts as converged.
            patience: Steps without a lower holdout loss before ``"early_stop"`` stops.
            sigma: The scale of a regression target; ``None`` uses the weighted standard deviation of ``y``.
            verbose: Print one line per run (its lambda, objective, holdout loss and steps) to stderr.
            n_jobs: Fit the lambdas of the path on this many threads (-1: one per lambda). The result does not
                depend on it; each running fit holds its own leaf indices (``n * n_trees`` bytes) and targets.

        Returns:
            The ensemble, with ``fit_report_``: a dict with ``objective_start`` (J at the start), ``objective``
            (J at the result), ``holdout_loss`` and ``holdout_loss_start`` (NaN without a holdout),
            ``iterations``, ``converged``, ``lambda`` (of the result, NaN with no gain), ``no_gain``, ``path``
            (one dict per run with ``lambda``, ``objective``, ``holdout_loss`` and ``iterations``),
            ``splits_used`` (the sum of the tree depths) and ``trees_removed`` (0). Objectives and losses are in
            the units of the fit (regression: ``y / sigma``).

        Raises:
            ValueError: If the strategy or optimizer is unknown, ``"path"`` or ``"early_stop"`` has no holdout,
                a target or weight has the wrong length, a weight is negative, ``lam``, ``sigma`` or a learning
                rate is out of range, or only one of ``X_holdout`` and ``y_holdout`` is given.
        """
        self._check(X_holdout, y_holdout, strategy)
        opt = self._optimizer(optimizer, learning_rate)
        lam = (1.0 if strategy == "fixed" else 1e-4) if lam is None else lam
        train = self._data(X, y, sample_weight)
        self.fit_report_ = self._refit(train, X_holdout, y_holdout, holdout_weight, strategy, lam, opt, max_iter,
                                       tol, patience, sigma, verbose, n_jobs)
        return self

    def prune(self, X, y, X_holdout=None, y_holdout=None, *, split_budget: int | None = None,
              max_bytes: int | None = None, strategy: str = "path", lam: float | None = None,
              optimizer="tree_newton", learning_rate: float | None = None, sample_weight=None,
              holdout_weight=None, max_iter: int = 200, tol: float = 1e-3, patience: int = 10,
              sigma: float | None = None, verbose: bool = False, n_jobs: int = 1) -> "ObliviousTreeEnsemble":
        """Cut the trees to a budget, then refit the leaves as :meth:`fit` does.

        Each tree is written in the level basis (a leaf value is the sum of one value per node on its path),
        iterative hard thresholding of the objective with ``lam`` chooses the levels each tree keeps, and the
        trees are cut to them; a tree cut to no level goes into the bias. A budget is a hard limit: the cut
        ensemble is kept even when the holdout loss is worse than without the cut.

        Args:
            X: The training features; the cut reads them and ``y`` only.
            y: The training target.
            X_holdout: Optional holdout features, as in :meth:`fit`.
            y_holdout: The holdout target.
            split_budget: At most this many split evaluations per observation (the sum of the kept tree depths).
            max_bytes: At most this many bytes of :meth:`to_bytes` (a level then costs its bytes in the current
                leaf type). Give exactly one of the two budgets.
            strategy: As in :meth:`fit`.
            lam: As in :meth:`fit`; also the lambda of the cut.
            optimizer: As in :meth:`fit`.
            learning_rate: As in :meth:`fit`.
            sample_weight: As in :meth:`fit`.
            holdout_weight: As in :meth:`fit`.
            max_iter: As in :meth:`fit`; also limits the iterations of the cut.
            tol: As in :meth:`fit`; also ends the cut.
            patience: As in :meth:`fit`.
            sigma: As in :meth:`fit`.
            verbose: As in :meth:`fit`.
            n_jobs: As in :meth:`fit`.

        Returns:
            The ensemble, with ``prune_report_``: the report of :meth:`fit` with ``trees_removed``, the number of
            trees the cut removed.

        Raises:
            ValueError: As :meth:`fit`, and if not exactly one budget is given or ``max_bytes`` is smaller than the
                ensemble without trees.
        """
        if (split_budget is None) == (max_bytes is None):
            raise ValueError("give split_budget or max_bytes, not both")
        self._check(X_holdout, y_holdout, strategy)
        opt = self._optimizer(optimizer, learning_rate)
        lam = (1.0 if strategy == "fixed" else 1e-4) if lam is None else lam
        train = self._data(X, y, sample_weight)
        removed = self._inner.prune(*train, lam, split_budget, max_bytes, max_iter, tol, sigma)
        report = self._refit(train, X_holdout, y_holdout, holdout_weight, strategy, lam, opt, max_iter, tol,
                             patience, sigma, verbose, n_jobs)
        report["trees_removed"] = removed
        self.prune_report_ = report
        return self

    def update(self, X, y, steps: int = 1, sample_weight=None, *, lam: float | None = None, optimizer=None,
               learning_rate: float | None = None, sigma: float | None = None) -> "ObliviousTreeEnsemble":
        """Adapt the leaf values and the bias to a batch of new data.

        The call for data that arrives over time, or that is too large for one :meth:`fit`: one call per batch.
        Runs exactly ``steps`` steps of the optimizer, anchored at the leaf values before the call. By default
        it continues the last fit: its ``lambda_``, ``sigma_`` (never computed from the batch, so all batches
        have the units of the fit) and ``optimizer_`` (Adam continues from its state). Without a fit before:
        lambda 1.0, sigma 1 and Tree-Newton.

        Args:
            X: The batch features (see :meth:`predict`).
            y: The batch target, same shape rules as in :meth:`fit`.
            steps: Number of optimizer steps; must be >= 1.
            sample_weight: Optional per-observation weights.
            lam: The penalty strength instead of ``lambda_``.
            optimizer: A fresh optimizer instead of ``optimizer_`` (as in :meth:`fit`).
            learning_rate: The learning rate of a fresh optimizer.
            sigma: The scale of a regression target instead of ``sigma_``.

        Returns:
            The ensemble, with ``update_report_``: a dict with ``objective_start`` (the batch objective at the
            leaf values before the call), ``objective`` (after the steps) and ``steps``.

        Raises:
            ValueError: If ``steps`` < 1, a target or weight has the wrong length, a weight is negative, or
                ``lam``, ``sigma`` or a learning rate is out of range.
        """
        if optimizer is not None or learning_rate is not None or not hasattr(self, "optimizer_"):
            self.optimizer_ = self._optimizer(optimizer or "tree_newton", learning_rate)
        self.lambda_ = lam if lam is not None else getattr(self, "lambda_", 1.0)
        self.sigma_ = sigma if sigma is not None else getattr(self, "sigma_", None)
        r = self._inner.update(*self._data(X, y, sample_weight), self.optimizer_, self.lambda_, steps, self.sigma_)
        self.sigma_ = r["sigma"]
        self.update_report_ = dict(objective_start=r["objective_start"], objective=r["objective"], steps=steps)
        return self

    def splits(self) -> "list[list[tuple[str, int, str, int]]]":
        """The splits of every tree, for inspection.

        Returns:
            One list per tree, ordered from the root level to the leaf level.
            Each split is a tuple ``(source, index, kind, arg)``: ``source`` is
            ``"numeric"`` (``index`` is the column of ``X``), ``"onehot"``
            (``index`` is the categorical feature index) or ``"ctr"`` (``index``
            is the CTR feature), ``kind`` is ``"gt"`` (``code > arg``) or
            ``"eq"`` (``code == arg``), and ``arg`` is the index of the border
            or value inside that feature. A depth-0 tree has an empty list.
        """
        n_trees = self._inner.info()["n_trees"]
        return [self._inner.splits(t) for t in range(n_trees)]

    def leaves(self) -> "list[np.ndarray]":
        """The leaf values of every tree, for inspection.

        Returns:
            One float64 array of shape ``(2**depth, n_outputs)`` per tree; row
            ``j`` is the leaf with index ``j`` (bit ``l`` of ``j`` is the outcome
            of the split at level ``l``). Int8 leaves are dequantized.
        """
        info = self._inner.info()
        k = info["n_outputs"]
        return [np.asarray(self._inner.leaves(t)).reshape(-1, k) for t in range(info["n_trees"])]

    def to_sklearn(self, X=None):
        """The ensemble as a scikit-learn gradient boosting model with the same margins; see
        :func:`boxwood.export.to_sklearn`.

        Args:
            X: Optional observations whose count per node goes into the exported trees.

        Returns:
            A fitted ``GradientBoostingRegressor`` or ``GradientBoostingClassifier``.

        Raises:
            ValueError: If the model has categorical features.
            ImportError: Without scikit-learn.
        """
        from boxwood.export import to_sklearn

        return to_sklearn(self, X)

    def bias(self) -> np.ndarray:
        """The bias, one float64 value per output.

        Returns:
            An array of shape ``(n_outputs,)``.
        """
        return np.asarray(self._inner.bias())

    def set_backend(self, name: str) -> None:
        """Choose the backend of the predictions and fits.

        Args:
            name: ``"scalar"``, ``"avx2"``, ``"avx512"``, ``"avx512_vbmi"``
                or ``"neon"``; ``""`` selects the best backend
                available on this CPU (see :func:`boxwood.backends`).
                ``"cuda"`` runs the trees of ``predict``, ``predict_margin``
                and ``leaf_index`` and the passes of ``fit``, ``prune`` and
                ``update`` on the GPU; the CPU still encodes the features.
                Its predictions are bit-identical to those of the CPU
                backends; its fits agree with the CPU's within rounding. The
                choice is not part of the serialized model.

        Raises:
            ValueError: If the name is unknown or the backend is not
                available here.
        """
        self._inner.set_backend(name)

    def set_threads(self, n: int) -> None:
        """Choose how many threads ``predict``, ``predict_margin``,
        ``leaf_index``, ``fit``, ``prune`` and ``update`` use.

        A prediction gives each thread a range of 256-observation blocks; inputs of
        fewer than 1,024 observations per thread use fewer threads. A fit sums over
        the observations in chunks of 4,096, which the threads share; its result
        is the same for every number of threads. The categorical columns of
        a DataFrame that pyarrow stores (``string[pyarrow]``) are converted on as many
        threads. The result does not depend on the number of threads. The choice is
        not part of the serialized model.

        Args:
            n: The number of threads; ``0`` uses one per hardware thread.
                The default is 1.

        Raises:
            ValueError: If ``n`` is negative.
        """
        if n < 0:
            raise ValueError("n must be >= 0")
        self._inner.set_threads(n)
        self._threads = n

    def set_leaf_type(self, name: str) -> None:
        """Change how the leaf values are stored.

        ``"int8"`` quantizes the float32 leaves in blocks of 64 consecutive
        trees: with ``M`` the largest absolute leaf value of a block, a tree
        gets the step ``(M / 127) / 2**d`` with the largest ``d <= 7`` for
        which its own largest absolute leaf value is at most ``M / 2**d``,
        and int8 codes ``q = round-half-away-from-zero(value / step)``
        clamped to ``[-127, 127]``; the value of a leaf is ``q * step``.
        Prediction sums the codes of a block as integers (exact), which makes
        int8 faster than float32; a margin moves by at most half the sum of
        the steps. ``"float32"`` stores the dequantized values again (rounded
        to float32). The leaf type is part of the serialized model and shows
        up in ``info()["leaf_type"]``.

        Args:
            name: ``"int8"`` or ``"float32"``.

        Raises:
            ValueError: If the name is neither ``"int8"`` nor ``"float32"``.
        """
        self._inner.set_leaf_type(name)

    def info(self) -> dict:
        """The shape of the ensemble.

        Returns:
            A dict with ``task`` (``"regression"``, ``"binary"`` or
            ``"multiclass"``), ``n_outputs`` (K), ``n_numeric`` (the number of
            numeric columns ``X`` must have), ``n_categorical`` (the number of
            categorical columns), ``n_trees``, ``n_splits``, ``tree_bytes``
            (the bytes of :meth:`to_bytes` the trees take; the rest is the
            input encoding, the bias and the header), ``leaf_type``
            (``"float32"`` or ``"int8"``),
            and ``numeric_flat_index`` / ``categorical_flat_index`` (the
            CatBoost column of every numeric / categorical feature).
        """
        return self._inner.info()

    def to_bytes(self) -> bytes:
        """Serialize the ensemble.

        Floats are stored raw, so a round trip through :meth:`from_bytes` is
        bit-exact.

        Returns:
            The serialized model.
        """
        return self._inner.to_bytes()

    @classmethod
    def from_bytes(cls, data: bytes) -> "ObliviousTreeEnsemble":
        """Load a model saved by :meth:`to_bytes`.

        Args:
            data: The bytes produced by :meth:`to_bytes`.

        Returns:
            The loaded ensemble.

        Raises:
            ValueError: If the bytes are damaged, truncated, of another
                version, or internally inconsistent.
        """
        return cls(_boxwood.Ensemble.from_bytes(data))

    def __getstate__(self) -> dict:
        """The model bytes and the fit state, so ``pickle`` and ``joblib`` work.

        Returns:
            The attributes, with the native ensemble as :meth:`to_bytes` and the optimizer as its name, settings
            and state.
        """
        state = {k: v for k, v in self.__dict__.items() if k not in ("_inner", "_num_idx", "_cat_idx")}
        state["model"] = self.to_bytes()
        if "optimizer_" in state:
            opt = state["optimizer_"]
            state["optimizer_"] = (type(opt).__name__, {k: copy.copy(getattr(opt, k))
                                                        for k in ("learning_rate", "t", "m", "v") if hasattr(opt, k)})
        return state

    def __setstate__(self, state) -> None:
        """Rebuild the ensemble from :meth:`__getstate__` output (or, from older versions, the model bytes).

        Args:
            state: What :meth:`__getstate__` returned.

        Raises:
            ValueError: If the bytes are damaged or of another version.
        """
        state = {"model": state} if isinstance(state, bytes) else dict(state)
        self._set_inner(_boxwood.Ensemble.from_bytes(state.pop("model")))
        if "optimizer_" in state:
            name, values = state["optimizer_"]
            opt = {cls.__name__: cls for cls in OPTIMIZERS.values()}[name]()
            for k, v in values.items():
                setattr(opt, k, v)
            state["optimizer_"] = opt
        self.__dict__.update(state)
