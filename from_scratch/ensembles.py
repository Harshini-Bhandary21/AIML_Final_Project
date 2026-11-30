"""Stacking ensemble from scratch."""
from __future__ import annotations

import numpy as np

from .linear import LogisticRegression


class StackingClassifier:
    """Stacking: a meta logistic regression learns how to combine base models using their OUT-OF-FOLD probabilities
    (each base prediction on a row comes from a model that never saw that row), so the meta-model is not fooled by overfit bases."""

    def __init__(self, make_models, cv=3, random_state=0):
        self.make_models, self.cv, self.random_state = make_models, cv, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y).astype(int)
        folds = np.random.default_rng(self.random_state).permutation(len(X)) % self.cv
        n_models = len(self.make_models())
        oof = np.zeros((len(X), n_models))
        for k in range(self.cv):
            tr, va = folds != k, folds == k
            for j, m in enumerate(self.make_models()):
                oof[va, j] = m.fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        self.models_ = [m.fit(X, y) for m in self.make_models()]       # final base models on all the training rows
        self.meta_ = LogisticRegression(C=1.0).fit(oof, y)
        return self

    def _base(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])

    def predict_proba(self, X):
        return self.meta_.predict_proba(self._base(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
