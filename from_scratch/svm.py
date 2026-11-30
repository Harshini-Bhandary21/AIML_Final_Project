"""RBF-kernel SVM / SVR from scratch.

An exact kernel SVM on ~10,000 rows needs a 10,000 x 10,000 kernel matrix (about 800 MB) and an SMO solver.  Here the
RBF kernel k(x,z)=exp(-gamma||x-z||^2) is approximated with Random Fourier Features (Rahimi & Recht, 2007):
    phi(x) = sqrt(2/D) cos(W x + b),  W ~ N(0, 2*gamma I),  b ~ U(0, 2*pi)   so that  phi(x).phi(z) ≈ k(x, z)
and a LINEAR SVM is trained on phi(x) with the Pegasos sub-gradient method (primal hinge / eps-insensitive loss).
"""
from __future__ import annotations

import numpy as np

from .linear import LogisticRegression


class _RFFSVM:
    def __init__(self, C=1.0, gamma=0.01, n_components=400, epochs=30, batch=256, random_state=0):
        self.C, self.gamma, self.D, self.epochs, self.batch, self.random_state = C, gamma, n_components, epochs, batch, random_state

    def _phi(self, X):
        return np.sqrt(2.0 / self.D) * np.cos(np.asarray(X, float) @ self.W_ + self.b_)

    def _sgd(self, Z, y, subgrad):
        n = len(Z); lam = 1.0 / (self.C * n)               # C-SVM  <->  lambda = 1 / (C n)
        rng = np.random.default_rng(self.random_state)
        w, b, t = np.zeros(Z.shape[1]), 0.0, 0
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for s in range(0, n, self.batch):
                ix = perm[s:s + self.batch]; t += 1
                eta = 1.0 / (lam * (t + 10.0 / lam / 100))   # decaying Pegasos step
                gw, gb = subgrad(Z[ix], y[ix], w, b)
                w = (1 - eta * lam) * w - eta * gw
                b -= eta * gb
        return w, b

    def _adam(self, Z, y, subgrad, lr=0.01):
        """Mini-batch Adam on  mean loss + lam/2 ||w||^2  (stable for the regression loss, where Pegasos' 1/(lam t) steps blow up)."""
        n = len(Z); lam = 1.0 / (self.C * n)
        rng = np.random.default_rng(self.random_state)
        th, m, v, t = np.zeros(Z.shape[1] + 1), np.zeros(Z.shape[1] + 1), np.zeros(Z.shape[1] + 1), 0
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            for s in range(0, n, self.batch):
                ix = perm[s:s + self.batch]; t += 1
                gw, gb = subgrad(Z[ix], y[ix], th[:-1], th[-1])
                g = np.r_[gw + lam * th[:-1], gb]
                m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
                th -= lr * (0.97 ** ep) * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        return th[:-1], th[-1]

    def _setup(self, X):
        rng = np.random.default_rng(self.random_state)
        self.W_ = rng.normal(0, np.sqrt(2 * self.gamma), (np.asarray(X).shape[1], self.D))
        self.b_ = rng.uniform(0, 2 * np.pi, self.D)


class SVC(_RFFSVM):
    """Hinge loss  max(0, 1 - y f(x)),  y in {-1,+1}.  Probabilities by Platt scaling (a 1-D logistic fit of the margin)."""

    def fit(self, X, y):
        self._setup(X)
        Z, yy = self._phi(X), np.where(np.asarray(y) > 0, 1.0, -1.0)

        def sub(Zb, yb, w, b):
            viol = yb * (Zb @ w + b) < 1
            return -(Zb[viol] * yb[viol, None]).sum(0) / len(Zb), -yb[viol].sum() / len(Zb)

        self.w_, self.bias_ = self._sgd(Z, yy, sub)
        self.platt_ = LogisticRegression(C=1e4).fit((Z @ self.w_ + self.bias_)[:, None], (yy > 0).astype(float))
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        return self._phi(X) @ self.w_ + self.bias_

    def predict_proba(self, X):
        return self.platt_.predict_proba(self.decision_function(X)[:, None])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class SVR(_RFFSVM):
    """Epsilon-insensitive loss  max(0, |y - f(x)| - eps)  (errors smaller than eps cost nothing)."""

    def __init__(self, C=10.0, gamma=0.01, epsilon=0.1, **kw):
        super().__init__(C, gamma, **kw); self.epsilon = epsilon

    def fit(self, X, y):
        self._setup(X)
        y = np.asarray(y, float); self.ym_, self.ys_ = y.mean(), y.std() or 1.0
        yy = (y - self.ym_) / self.ys_
        Z, eps = self._phi(X), self.epsilon

        def sub(Zb, yb, w, b):
            r = Zb @ w + b - yb
            s = np.where(r > eps, 1.0, np.where(r < -eps, -1.0, 0.0))
            return (Zb * s[:, None]).sum(0) / len(Zb), s.sum() / len(Zb)

        self.w_, self.bias_ = self._adam(Z, yy, sub)
        return self

    def predict(self, X):
        return (self._phi(X) @ self.w_ + self.bias_) * self.ys_ + self.ym_
