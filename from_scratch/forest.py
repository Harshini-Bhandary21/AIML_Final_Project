"""Random Forest and Extra Trees from scratch (bagging of the CART tree in tree.py)."""
from __future__ import annotations

import numpy as np

from .tree import DecisionTree


class _Forest:
    splitter = "best"
    bootstrap = True

    def __init__(self, task="clf", n_estimators=100, max_depth=None, min_samples_leaf=1, max_features=0.33, random_state=0):
        self.task, self.n_estimators, self.max_depth = task, n_estimators, max_depth
        self.min_samples_leaf, self.max_features, self.random_state = min_samples_leaf, max_features, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        if self.task == "clf":
            self.classes_ = np.unique(y)
        self.trees_ = []
        for t in range(self.n_estimators):
            rows = rng.integers(0, n, n) if self.bootstrap else np.arange(n)       # bootstrap sample: n draws with replacement
            tr = DecisionTree(self.task, max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                              max_features=self.max_features, splitter=self.splitter, random_state=int(rng.integers(1 << 31)))
            if self.task == "clf":                                                  # make sure both classes are known to the tree
                tr.fit(X[rows], y[rows])
                tr.classes_ = self.classes_ if len(tr.classes_) == len(self.classes_) else tr.classes_
            else:
                tr.fit(X[rows], y[rows])
            self.trees_.append(tr)
        imp = np.mean([t.feature_importances_ for t in self.trees_], axis=0)
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        out = np.zeros((len(X), len(self.classes_)))
        for t in self.trees_:
            pr = t.predict_proba(X)
            if pr.shape[1] == len(self.classes_):
                out += pr
            else:                                                                   # a bootstrap with a single class
                out[:, int(t.classes_[0])] += 1.0
        return out / len(self.trees_)

    def predict(self, X):
        if self.task == "clf":
            return self.classes_[self.predict_proba(X).argmax(1)]
        X = np.asarray(X, float)
        return np.mean([t.predict(X) for t in self.trees_], axis=0)


class RandomForest(_Forest):
    """Bootstrap rows + a random subset of features at every split; predictions are averaged (variance reduction)."""


class ExtraTrees(_Forest):
    """Like a random forest but every split uses a RANDOM threshold per candidate feature and no bootstrap."""
    splitter = "random"
    bootstrap = False
