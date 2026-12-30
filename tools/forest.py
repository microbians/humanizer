"""Tree ensembles as plain tables of numbers: safe to open, and free of the library that trained them.

A model trained with scikit-learn is saved with `save` and read back with `read`; `predict` gives what it gave.
"""
import numpy as np

ROWS = 4000  # predicted at a time


def under(threshold):
    """The largest float32 not above each threshold, so that float32 inputs fall on the same side as before."""
    near = threshold.astype(np.float32)
    return np.where(near > threshold, np.nextafter(near, np.float32(-np.inf)), near).astype(np.float32)


def tables(model):
    """[(feature, threshold, left, right, missing goes left, is leaf, value)] per tree, then base and share of each tree."""
    if hasattr(model, "estimators_"):  # a forest: the mean of its trees
        trees = []
        for tree in (estimator.tree_ for estimator in model.estimators_):
            leaf = tree.children_left < 0
            trees.append((tree.feature, tree.threshold, tree.children_left, tree.children_right, np.zeros(tree.node_count, bool), leaf, tree.value[:, :, 0]))
        return trees, np.zeros(model.n_outputs_), 1 / len(trees)
    trees = []  # gradient boosting: the sum of its trees over a base
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        if nodes["is_categorical"].any():
            raise ValueError("categorical splits are not kept")
        trees.append((nodes["feature_idx"], nodes["num_threshold"], nodes["left"], nodes["right"], nodes["missing_go_to_left"] > 0, nodes["is_leaf"] > 0, nodes["value"][:, None]))
    return trees, np.ravel(model._baseline_prediction), 1.0


def save(model, path):
    trees, base, share = tables(model)
    first = np.insert(np.cumsum([len(tree[0]) for tree in trees]), 0, 0)
    feature, threshold, left, right, missing, leaf, value = (np.concatenate([tree[k] for tree in trees]) for k in range(7))
    offset = np.repeat(first[:-1], np.diff(first))
    here = np.arange(len(feature))  # a leaf leads to itself
    with open(path, "wb") as file:
        np.savez_compressed(file, feature=np.where(leaf, 0, feature).astype(np.int16), threshold=under(np.where(leaf, 0, threshold)),
                            left=np.where(leaf, here, left.astype(np.int64) + offset).astype(np.int32),
                            right=np.where(leaf, here, right.astype(np.int64) + offset).astype(np.int32), missing_left=missing,
                            value=value.astype(np.float32), first=first[:-1].astype(np.int32), base=base, share=share,
                            chance=hasattr(model, "predict_proba"))


class Forest:
    def __init__(self, stored):
        self.__dict__.update(stored)

    def predict(self, x):
        """One value per row, or a row of them; the chance of a yes for a model that says yes or no."""
        x = np.asarray(x, np.float32)
        out = np.concatenate([self.fall(x[k:k + ROWS]) for k in range(0, len(x), ROWS)]) if len(x) else np.zeros((0, self.value.shape[1]))
        out = out[:, 0] if out.shape[1] == 1 else out
        return 1 / (1 + np.exp(-out)) if self.chance else out

    def fall(self, x):
        at = np.tile(self.first, (len(x), 1))
        row = np.arange(len(x))[:, None]
        while True:
            seen = x[row, self.feature[at]]
            goes_left = np.where(np.isnan(seen), self.missing_left[at], seen <= self.threshold[at])
            after = np.where(goes_left, self.left[at], self.right[at])
            if (after == at).all():
                return self.value[at].astype(float).sum(1) * self.share + self.base
            at = after


def read(path):
    with np.load(path, allow_pickle=False) as stored:
        return Forest({name: stored[name] for name in stored.files})
