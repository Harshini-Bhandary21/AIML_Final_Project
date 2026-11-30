"""Pre-processing, pipeline glue and metrics, all NumPy only."""
from __future__ import annotations

import numpy as np


class SimpleImputer:
    """Replace NaN by the column median learned on the training rows."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        with np.errstate(all="ignore"):
            med = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isnan(med), 0.0, med)
        return self

    def transform(self, X):
        X = np.array(X, float, copy=True)
        r, c = np.where(np.isnan(X))
        X[r, c] = self.median_[c]
        return X

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class StandardScaler:
    """z = (x - mean) / std, learned on the training rows."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = X.mean(0)
        sd = X.std(0)
        self.scale_ = np.where(sd < 1e-12, 1.0, sd)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class Pipeline:
    """Chain of transformers followed by one model: fit() fits them in order, predict() applies them."""

    def __init__(self, *steps):
        self.steps = list(steps)

    def fit(self, X, y):
        X = np.asarray(X, float)
        for s in self.steps[:-1]:
            X = s.fit_transform(X, y) if hasattr(s, "fit_transform") else s.fit(X, y).transform(X)
        self.steps[-1].fit(X, y)
        return self

    def _t(self, X):
        X = np.asarray(X, float)
        for s in self.steps[:-1]:
            X = s.transform(X)
        return X

    def predict(self, X):
        return self.steps[-1].predict(self._t(X))

    def predict_proba(self, X):
        return self.steps[-1].predict_proba(self._t(X))


def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def logsumexp(a, axis=1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


# ------------------------------------------------------------------ metrics
def roc_auc(y, s):
    """Area under the ROC curve = probability a random positive is scored above a random negative (rank formula)."""
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ss = s[order]
    i = 0
    while i < len(s):                                   # average ranks for ties
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, s):
    """PR-AUC as average precision: sum over thresholds of (recall step) x (precision)."""
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort"); y, s = y[o], s[o]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    d = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps, fps = tps[d], fps[d]
    prec, rec = tps / (tps + fps), tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def log_loss(y, p, eps=1e-15):
    p = np.clip(np.asarray(p, float), eps, 1 - eps); y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def recall_at_top(y, s, frac=0.2):
    """Share of true failures caught inside the top `frac` highest-scored rows."""
    y = np.asarray(y).astype(int); k = max(1, int(round(frac * len(y))))
    return float(y[np.argsort(-s, kind="mergesort")[:k]].sum() / max(1, y.sum()))


def clf_scores(y, p):
    return {"PR_AUC": average_precision(y, p), "ROC_AUC": roc_auc(y, p), "LogLoss": log_loss(y, p), "Recall@top20%": recall_at_top(y, p)}


def reg_scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    mse = float(np.mean((y - p) ** 2))
    return {"RMSE": mse ** 0.5, "MAE": float(np.mean(np.abs(y - p))), "R2": float(1 - mse / np.mean((y - y.mean()) ** 2))}
