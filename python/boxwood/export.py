"""Exports of an ensemble to other libraries."""

import numpy as np


def to_sklearn(ensemble, X=None):
    """The ensemble as a scikit-learn gradient boosting model with the same margins.

    An oblivious tree of depth ``d`` becomes a complete binary decision tree of depth ``d``: the nodes of level ``l``
    test the split of level ``l``, ``x <= border`` going left, so the leaf reached is the oblivious tree's leaf
    index. The trees go into a ``GradientBoostingRegressor`` (regression) or ``GradientBoostingClassifier`` with
    learning rate 1 and a zero start; the bias is added to the leaves of the first tree, and a classifier with
    ``K`` classes has ``K`` trees per stage. The raw prediction (``predict`` of the regressor, ``decision_function``
    of the classifier) is the margin of ``predict_margin``, and ``predict_proba`` its sigmoid or softmax, up to
    float64 rounding (scikit-learn adds the bias with the first tree, boxwood before the trees). A refitted, pruned
    or int8 ensemble exports its own leaves and trees.

    Args:
        ensemble: An ``ObliviousTreeEnsemble`` with numeric features only.
        X: Optional observations (as for ``predict``) whose count per node goes into ``n_node_samples``; some
            tools read it, for example to order the branches of generated code. Without ``X`` every leaf counts 1.

    Returns:
        A fitted ``GradientBoostingRegressor`` or ``GradientBoostingClassifier``; a classifier's classes are
        ``0 .. K - 1``.

    Raises:
        ValueError: If the model has categorical features: their splits test boxwood's codes (one-hot values, CTR
            tables), which a scikit-learn tree cannot compute.
        ImportError: Without scikit-learn.

    Note:
        The trees send missing values the way boxwood does (``missing_go_to_left``), but scikit-learn's gradient
        boosting models reject NaN in their input, so predict without missing values there.
    """
    try:
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.tree._tree import Tree
    except ImportError as e:
        raise ImportError("to_sklearn needs scikit-learn: pip install scikit-learn") from e

    info = ensemble.info()
    K, task, n_features = info["n_outputs"], info["task"], info["n_numeric"]
    splits = ensemble.splits()
    if info["n_categorical"] or any(s[0] != "numeric" for tree in splits for s in tree):
        raise ValueError("only models with numeric features only can be exported to scikit-learn")
    borders = {column: (np.asarray(b, dtype=np.float32), nan_high)
               for column, b, nan_high in ensemble._inner.numeric_borders()}
    leaves, bias = ensemble.leaves(), ensemble.bias()
    leaf_index = ensemble.leaf_index(X) if X is not None else None

    # Fitting on two observations per class sets every attribute the predictions read; the trees are replaced.
    n_classes = 2 if task == "binary" else K
    y0 = np.arange(2.0) if task == "regression" else np.arange(2 * n_classes) % n_classes
    cls = GradientBoostingRegressor if task == "regression" else GradientBoostingClassifier
    gb = cls(n_estimators=1, learning_rate=1.0, init="zero", max_depth=1).fit(np.zeros((len(y0), n_features)), y0)
    node_fields = Tree(n_features, np.array([1], dtype=np.intp), 1).__getstate__()["nodes"].dtype

    T = len(leaves)
    estimators = np.empty((T, K), dtype=object)
    for t in range(T):
        counts = (np.bincount(leaf_index[:, t], minlength=len(leaves[t])) if leaf_index is not None
                  else np.zeros(len(leaves[t]), dtype=np.int64))
        for k in range(K):
            values = leaves[t][:, k] + (bias[k] if t == 0 else 0.0)
            estimators[t, k] = _tree(splits[t], borders, values, counts, n_features, node_fields, Tree,
                                     DecisionTreeRegressor)
    gb.estimators_, gb.n_estimators, gb.n_estimators_ = estimators, T, T
    gb.train_score_ = np.zeros(T)
    return gb


def _tree(splits, borders, values, counts, n_features, node_fields, Tree, DecisionTreeRegressor):
    """One output of one oblivious tree as a fitted ``DecisionTreeRegressor`` (see to_sklearn); ``counts`` holds
    the observations of each leaf. A node's count is its observations plus one per leaf below it, so no count is 0
    (tools divide by them)."""
    depth = len(splits)
    nodes, node_values = [], []

    def add(level, leaf):
        """Adds the subtree at `level` on the path `leaf`; returns its index and count."""
        i = len(nodes)
        nodes.append(None)
        node_values.append(0.0)
        if level == depth:
            count = int(counts[leaf]) + 1
            nodes[i] = dict(left_child=-1, right_child=-1, feature=-2, threshold=-2.0, impurity=0.0,
                            n_node_samples=count, weighted_n_node_samples=float(count), missing_go_to_left=0)
            node_values[i] = values[leaf]
            return i, count
        _, column, _, arg = splits[level]
        column_borders, nan_high = borders[column]
        left, n_left = add(level + 1, leaf)
        right, n_right = add(level + 1, leaf | (1 << level))  # bit `level` is the split's outcome x > border
        count = n_left + n_right
        nodes[i] = dict(left_child=left, right_child=right, feature=column, threshold=float(column_borders[arg]),
                        impurity=0.0, n_node_samples=count, weighted_n_node_samples=float(count),
                        missing_go_to_left=0 if nan_high else 1)
        return i, count

    add(0, 0)
    tree = Tree(n_features, np.array([1], dtype=np.intp), 1)
    rows = [tuple(node[name] for name in node_fields.names) for node in nodes]
    tree.__setstate__(dict(max_depth=depth, node_count=len(nodes), nodes=np.array(rows, dtype=node_fields),
                           values=np.array(node_values, dtype=np.float64).reshape(-1, 1, 1)))
    estimator = DecisionTreeRegressor(max_depth=depth)
    estimator.tree_, estimator.n_features_in_, estimator.n_outputs_ = tree, n_features, 1
    estimator.max_features_ = n_features
    return estimator
