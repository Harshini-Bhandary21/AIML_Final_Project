"""Gradient Boosting from scratch (Friedman): trees fitted one after another to the gradient of the loss."""
from __future__ import annotations

import numpy as np

from .tree import DecisionTree
from .utils import sigmoid


# =====================================================================================================================
# Gradient boosting (Friedman): every round fits a small regression tree to the negative gradient
# =====================================================================================================================
class GradientBoosting:
    """F_m(x) = F_{m-1}(x) + lr · tree_m(x).

    Classification (log-loss): the tree is fitted to the residual y - p, then each leaf value is replaced by the Newton
    step  Σ(y-p) / Σ p(1-p)  over the rows in that leaf.   Regression: 'squared' or 'huber' loss, tree fitted to the
    (clipped) residual.
    """

    def __init__(self, task="clf", n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0, loss="squared",
                 min_samples_leaf=1, random_state=0):
        self.task, self.n_estimators, self.learning_rate, self.max_depth = task, n_estimators, learning_rate, max_depth
        self.subsample, self.loss, self.min_samples_leaf, self.random_state = subsample, loss, min_samples_leaf, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        if self.task == "clf":
            p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
            self.f0_ = np.log(p0 / (1 - p0))
        else:
            self.f0_ = float(np.median(y) if self.loss == "huber" else y.mean())
        F = np.full(n, self.f0_)
        self.trees_, self.leaf_values_ = [], []
        for m in range(self.n_estimators):
            if self.task == "clf":
                pr = sigmoid(F); g = y - pr; h = pr * (1 - pr)
            else:
                r = y - F
                if self.loss == "huber":
                    delta = np.quantile(np.abs(r), 0.9)
                    g = np.clip(r, -delta, delta)
                else:
                    g = r
                h = np.ones(n)
            rows = np.arange(n) if self.subsample >= 1 else rng.choice(n, int(self.subsample * n), replace=False)
            tree = DecisionTree("reg", max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf, random_state=m).fit(X[rows], g[rows])
            leaf = tree.apply(X[rows])
            nn = tree.n_nodes_
            num = np.bincount(leaf, weights=g[rows], minlength=nn)
            den = np.bincount(leaf, weights=h[rows], minlength=nn)
            vals = num / np.maximum(den, 1e-12) if self.task == "clf" else num / np.maximum(np.bincount(leaf, minlength=nn), 1)
            F += self.learning_rate * vals[tree.apply(X)]
            self.trees_.append(tree); self.leaf_values_.append(vals)
        return self

    def decision_function(self, X, n_rounds=None):
        X = np.asarray(X, float)
        F = np.full(len(X), self.f0_)
        for t, v in list(zip(self.trees_, self.leaf_values_))[: n_rounds or len(self.trees_)]:
            F += self.learning_rate * v[t.apply(X)]
        return F

    def predict_proba(self, X, n_rounds=None):
        p = sigmoid(self.decision_function(X, n_rounds))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int) if self.task == "clf" else self.decision_function(X)
