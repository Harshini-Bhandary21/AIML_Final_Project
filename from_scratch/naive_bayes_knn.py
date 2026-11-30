"""Gaussian Naive Bayes and k-Nearest Neighbours from scratch."""
from __future__ import annotations

import numpy as np

from .utils import logsumexp


class GaussianNB:
    """P(class | x) ∝ P(class) · Π_j N(x_j | μ_cj, σ²_cj)  — features assumed independent given the class."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        eps = self.var_smoothing * X.var(0).max()
        self.theta_ = np.array([X[y == c].mean(0) for c in self.classes_])
        self.var_ = np.array([X[y == c].var(0) for c in self.classes_]) + eps
        self.prior_ = np.array([(y == c).mean() for c in self.classes_])
        return self

    def _jll(self, X):
        X = np.asarray(X, float)
        out = []
        for k in range(len(self.classes_)):
            ll = -0.5 * (np.log(2 * np.pi * self.var_[k]) + (X - self.theta_[k]) ** 2 / self.var_[k]).sum(1)
            out.append(np.log(self.prior_[k]) + ll)
        return np.column_stack(out)

    def predict_proba(self, X):
        j = self._jll(X)
        return np.exp(j - logsumexp(j)[:, None])

    def predict(self, X):
        return self.classes_[self._jll(X).argmax(1)]


class _KNN:
    def __init__(self, n_neighbors=5, weights="uniform", chunk=500):
        self.n_neighbors, self.weights, self.chunk = n_neighbors, weights, chunk

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y)
        self.sq_ = (self.X_ ** 2).sum(1)
        return self

    def _neighbours(self, X):
        X = np.asarray(X, float); k = self.n_neighbors
        for s in range(0, len(X), self.chunk):
            B = X[s:s + self.chunk]
            d2 = np.maximum((B ** 2).sum(1)[:, None] - 2 * B @ self.X_.T + self.sq_[None, :], 0)     # Euclidean² by expansion
            idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
            yield idx, np.sqrt(np.take_along_axis(d2, idx, 1))

    def _w(self, d):
        if self.weights == "uniform":
            return np.ones_like(d)
        w = 1.0 / np.maximum(d, 1e-12)
        zero = (d < 1e-12).any(1)
        w[zero] = (d[zero] < 1e-12).astype(float)        # exact matches dominate
        return w


class KNNClassifier(_KNN):
    def predict_proba(self, X):
        out = []
        for idx, d in self._neighbours(X):
            w = self._w(d); lab = self.y_[idx].astype(int)
            p1 = (w * lab).sum(1) / w.sum(1)
            out.append(np.c_[1 - p1, p1])
        return np.vstack(out)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class KNNRegressor(_KNN):
    def predict(self, X):
        out = []
        for idx, d in self._neighbours(X):
            w = self._w(d)
            out.append((w * self.y_[idx]).sum(1) / w.sum(1))
        return np.concatenate(out)
