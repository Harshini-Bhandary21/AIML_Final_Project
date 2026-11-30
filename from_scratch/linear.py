"""Linear family from scratch: OLS, Ridge, Lasso, Elastic Net, Logistic regression, Polynomial regression."""
from __future__ import annotations

from itertools import combinations, combinations_with_replacement

import numpy as np

from .utils import sigmoid


class LinearRegression:
    """Ordinary least squares: w = argmin ||y - Xw - b||^2, solved with a least-squares routine."""

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        A = np.c_[np.ones(len(X)), X]
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        self.intercept_, self.coef_ = sol[0], sol[1:]
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class Ridge:
    """L2-penalised least squares, closed form: w = (XᵀX + αI)⁻¹ Xᵀy  (data centred so the intercept is not penalised)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        xm, ym = X.mean(0), y.mean()
        Xc = X - xm
        self.coef_ = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
        self.intercept_ = ym - xm @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


def _soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


class ElasticNet:
    """Minimises 1/(2n)||y-Xw||² + α·ρ·||w||₁ + α(1-ρ)/2·||w||²  by cyclic coordinate descent (soft-thresholding)."""

    def __init__(self, alpha=1.0, l1_ratio=0.5, max_iter=2000, tol=1e-6):
        self.alpha, self.l1_ratio, self.max_iter, self.tol = alpha, l1_ratio, max_iter, tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, p = X.shape
        xm, ym = X.mean(0), y.mean()
        Xc, r = X - xm, y - ym
        w = np.zeros(p)
        z = (Xc ** 2).sum(0) / n
        l1, l2 = self.alpha * self.l1_ratio, self.alpha * (1 - self.l1_ratio)
        for it in range(self.max_iter):
            big = 0.0
            for j in range(p):
                if z[j] == 0:
                    continue
                old = w[j]
                rho = Xc[:, j] @ r / n + old * z[j]
                w[j] = _soft(rho, l1) / (z[j] + l2)
                if w[j] != old:
                    r -= Xc[:, j] * (w[j] - old)
                    big = max(big, abs(w[j] - old))
            if big < self.tol:
                break
        self.n_iter_ = it + 1
        self.coef_, self.intercept_ = w, ym - xm @ w
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class Lasso(ElasticNet):
    """Elastic net with l1_ratio = 1 (pure L1 penalty: some weights become exactly zero)."""

    def __init__(self, alpha=1.0, max_iter=2000, tol=1e-6):
        super().__init__(alpha, 1.0, max_iter, tol)


class LogisticRegression:
    """Binary logistic regression.  Loss = C·Σ log-loss + penalty.

    l2: Newton–Raphson / IRLS, w ← w − H⁻¹ g, with H = XᵀSX + I/C, S = diag(p(1-p)).
    l1: FISTA proximal gradient (soft-thresholding step).
    """

    def __init__(self, C=1.0, penalty="l2", max_iter=100, tol=1e-7):
        self.C, self.penalty, self.max_iter, self.tol = C, penalty, max_iter, tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, p = X.shape
        A = np.c_[np.ones(n), X]
        w = np.zeros(p + 1)
        reg = np.r_[0.0, np.ones(p)]                          # intercept not penalised
        if self.penalty == "l2":
            for it in range(self.max_iter):
                pr = sigmoid(A @ w)
                g = A.T @ (pr - y) + reg * w / self.C
                H = (A * (pr * (1 - pr))[:, None]).T @ A + np.diag(reg / self.C) + 1e-8 * np.eye(p + 1)
                step = np.linalg.solve(H, g)
                w -= step
                if np.abs(step).max() < self.tol:
                    break
        else:
            L = 0.25 * np.linalg.norm(A, 2) ** 2
            t, v, tk = 1.0 / L, w.copy(), 1.0
            for it in range(max(self.max_iter, 400)):
                g = A.T @ (sigmoid(A @ v) - y)
                wn = v - t * g
                wn[1:] = _soft(wn[1:], t / self.C)
                tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
                v = wn + (tk - 1) / tn * (wn - w)
                if np.abs(wn - w).max() < self.tol:
                    w = wn
                    break
                w, tk = wn, tn
        self.intercept_, self.coef_ = w[0], w[1:]
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class PolynomialRegression:
    """Polynomial regression on SELECTED features.

    The `top_k` columns most correlated (|r|) with y are picked on the training rows, expanded to all powers/products up
    to `degree` (x², x·z, x³ …), appended to the original columns, and a Ridge model is fitted on the result.
    """

    def __init__(self, degree=2, top_k=8, alpha=10.0, interaction_only=False):
        self.degree, self.top_k, self.alpha, self.interaction_only = degree, top_k, alpha, interaction_only

    def _terms(self, X):
        S = X[:, self.idx_]
        pick = combinations if self.interaction_only else combinations_with_replacement
        cols = [np.prod(S[:, list(c)], axis=1) for d in range(2, self.degree + 1) for c in pick(range(S.shape[1]), d)]
        return np.column_stack(cols) if cols else np.empty((len(X), 0))

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Xc, yc = X - X.mean(0), y - y.mean()
        r = np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
        self.idx_ = np.argsort(-r)[: min(self.top_k, X.shape[1])]
        Z = np.c_[X, self._terms(X)]
        self.mu_, self.sd_ = Z.mean(0), np.where(Z.std(0) < 1e-12, 1.0, Z.std(0))     # squares are not on the same scale
        self.ridge_ = Ridge(self.alpha).fit((Z - self.mu_) / self.sd_, y)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return self.ridge_.predict((np.c_[X, self._terms(X)] - self.mu_) / self.sd_)
