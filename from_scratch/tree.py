"""CART decision tree (classification + regression) and the traversal helper shared by every tree model."""
from __future__ import annotations

import numpy as np


def apply_tree(feature, thr, left, right, X):
    """Leaf id of every row: start at the root and follow  x[f] <= thr  to the left child, otherwise right."""
    node = np.zeros(len(X), dtype=int)
    while True:
        f = feature[node]
        act = np.where(f >= 0)[0]
        if len(act) == 0:
            return node
        go_left = X[act, f[act]] <= thr[node[act]]
        node[act] = np.where(go_left, left[node[act]], right[node[act]])


class DecisionTree:
    """Greedy CART.

    criterion  'gini' | 'entropy' (classification)  or 'mse' (regression).
    splitter   'best' (scan every threshold, vectorised with sorting + cumulative sums) or 'random' (Extra-Trees: one random
               threshold per feature).
    Every criterion is turned into one score to MAXIMISE for a split:
        gini / mse :  Σ_k  S_left,k² / n_left  +  Σ_k  S_right,k² / n_right      (S = class counts, or Σy for regression)
        entropy    :  Σ_k  S_left,k · ln(S_left,k / n_left)  +  (same for right)
    which is equivalent to minimising the weighted child impurity.
    """

    def __init__(self, task="clf", criterion=None, max_depth=None, min_samples_leaf=1, max_features=None,
                 splitter="best", random_state=0):
        self.task, self.max_depth, self.min_samples_leaf = task, max_depth, min_samples_leaf
        self.criterion = criterion or ("gini" if task == "clf" else "mse")
        self.max_features, self.splitter, self.random_state = max_features, splitter, random_state

    # ------------------------------------------------------------------ scoring
    def _score(self, L, R, nl, nr):
        if self.criterion == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                a = np.where(L > 0, L * np.log(L / nl[..., None]), 0.0).sum(-1)
                b = np.where(R > 0, R * np.log(R / nr[..., None]), 0.0).sum(-1)
            return a + b
        return (L ** 2).sum(-1) / nl + (R ** 2).sum(-1) / nr

    def _best_split(self, X, Y, feats):
        m, msl = len(X), self.min_samples_leaf
        if m < 2 * msl:
            return None
        tot = Y.sum(0)
        best = (None, None, -np.inf)
        if self.splitter == "best":
            Xs = X[:, feats]
            order = np.argsort(Xs, axis=0, kind="stable")
            xs = np.take_along_axis(Xs, order, 0)
            cs = np.cumsum(Y[order], axis=0)                                   # (m, f, K) running class sums
            L = cs[msl - 1:m - msl]
            nl = np.arange(msl, m - msl + 1, dtype=float)[:, None]
            R = tot - L
            nr = m - nl
            valid = xs[msl - 1:m - msl] < xs[msl:m - msl + 1]                  # only between two different values
            if not valid.any():
                return None
            sc = np.where(valid, self._score(L, R, nl, nr), -np.inf)
            i, j = np.unravel_index(np.argmax(sc), sc.shape)
            thr = (xs[msl - 1 + i, j] + xs[msl + i, j]) / 2
            if thr >= xs[msl + i, j]:
                thr = xs[msl - 1 + i, j]
            best = (feats[j], thr, sc[i, j])
        else:
            rng = self._rng
            for f in feats:
                lo, hi = X[:, f].min(), X[:, f].max()
                if lo == hi:
                    continue
                t = rng.uniform(lo, hi)
                msk = X[:, f] <= t
                n1 = int(msk.sum())
                if n1 < msl or m - n1 < msl:
                    continue
                L = Y[msk].sum(0)
                s = self._score(L[None], (tot - L)[None], np.array([float(n1)]), np.array([float(m - n1)]))[0]
                if s > best[2]:
                    best = (f, t, s)
        if best[0] is None:
            return None
        return best

    def _parent_score(self, Y):
        tot, m = Y.sum(0), float(len(Y))
        if self.criterion == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                return float(np.where(tot > 0, tot * np.log(tot / m), 0.0).sum())
        return float((tot ** 2).sum() / m)

    # ------------------------------------------------------------------ fit / predict
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        n, p = X.shape
        self._rng = np.random.default_rng(self.random_state)
        if self.task == "clf":
            self.classes_ = np.unique(y)
            Y = (y[:, None] == self.classes_[None, :]).astype(float)
        else:
            Y = y.astype(float)[:, None]
        mf = self.max_features
        k = p if mf is None else (max(1, int(round(mf * p))) if isinstance(mf, float) else int(mf))
        feature, thr, left, right, value, importance = [], [], [], [], [], np.zeros(p)
        max_depth = self.max_depth or 10 ** 9

        def build(idx, depth):
            node = len(feature)
            feature.append(-1); thr.append(0.0); left.append(-1); right.append(-1)
            Yn = Y[idx]
            value.append(Yn.mean(0))
            if depth >= max_depth or len(idx) < 2 * self.min_samples_leaf or (self.task == "clf" and (Yn.sum(0) == len(idx)).any()):
                return node
            feats = np.arange(p) if k >= p else self._rng.choice(p, k, replace=False)
            res = self._best_split(X[idx], Yn, feats)
            if res is None:
                return node
            f, t, sc = res
            gain = sc - self._parent_score(Yn)
            if gain <= 1e-12:
                return node
            msk = X[idx, f] <= t
            feature[node], thr[node] = int(f), float(t)
            importance[f] += gain
            left[node] = build(idx[msk], depth + 1)
            right[node] = build(idx[~msk], depth + 1)
            return node

        build(np.arange(n), 0)
        self.feature_, self.thr_ = np.array(feature), np.array(thr)
        self.left_, self.right_, self.value_ = np.array(left), np.array(right), np.array(value)
        self.feature_importances_ = importance / importance.sum() if importance.sum() > 0 else importance
        self.n_nodes_ = len(feature)
        return self

    def apply(self, X):
        return apply_tree(self.feature_, self.thr_, self.left_, self.right_, np.asarray(X, float))

    def predict_value(self, X):
        return self.value_[self.apply(X)]

    def predict_proba(self, X):
        v = self.predict_value(X)
        if v.shape[1] == 1:                          # training data had one class only
            v = np.c_[1 - v, v]
        return v

    def predict(self, X):
        if self.task == "clf":
            return self.classes_[self.predict_value(X).argmax(1)]
        return self.predict_value(X)[:, 0]
