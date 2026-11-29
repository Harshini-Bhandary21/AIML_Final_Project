"""Explanations: TreeSHAP for tree models, coefficients for linear models, permutation importance otherwise."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from . import data as D

TREE_KEYS = ("rf_", "et_", "dt_", "gb_", "xgb_", "lgb_")


def _split(model: Pipeline):
    """(preprocessing steps, final estimator) of a model pipeline."""
    return model[:-1], model[-1]


def is_tree(key: str) -> bool:
    return key.startswith(TREE_KEYS)


def shap_values(model: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """SHAP values (n, features) for class 1 / regression output, plus the expected value."""
    pre, core = _split(model)
    Xt = pre.transform(X) if len(pre) else X.values
    ex = shap.TreeExplainer(core)
    sv = ex.shap_values(Xt, check_additivity=False)
    base = ex.expected_value
    if isinstance(sv, list):
        sv, base = sv[1], base[1]
    elif getattr(sv, "ndim", 2) == 3:
        sv, base = sv[:, :, 1], np.atleast_1d(base)[1]
    return np.asarray(sv), float(np.atleast_1d(base)[0] if np.ndim(base) else base)


def global_importance(model: Pipeline, key: str, X: pd.DataFrame, y: pd.Series, task: str, n: int = 400) -> dict:
    """Mean |SHAP| (trees), |coef| x std (linear) or permutation importance (others) on a sample of rows."""
    Xs = X.sample(min(n, len(X)), random_state=0)
    feats = list(X.columns)
    if is_tree(key):
        sv, _ = shap_values(model, Xs)
        imp, method = np.abs(sv).mean(0), "mean |SHAP| (TreeSHAP)"
        dep = {c: {"x": Xs[c].round(3).tolist(), "shap": sv[:, i].round(4).tolist()} for i, c in enumerate(feats)
               if c in feats[:0] or i in np.argsort(-imp)[:4]}
    else:
        core = model[-1]
        coef = getattr(core, "coef_", None)
        if coef is not None:
            pre = model[:-1]
            sd = pre.transform(Xs).std(0) if len(pre) else Xs.std().values
            imp, method, dep = np.abs(np.ravel(coef)) * (sd if len(sd) == len(np.ravel(coef)) else 1), "|coefficient| x feature std", {}
        else:
            r = permutation_importance(model, Xs, y.loc[Xs.index], n_repeats=3, random_state=0, n_jobs=1,
                                       scoring="average_precision" if task == "clf" else "neg_root_mean_squared_error")
            imp, method, dep = r.importances_mean, "permutation importance", {}
    order = np.argsort(-imp)[:20]
    return {"method": method, "items": [{"feature": feats[i], "importance": float(imp[i]), "description": D.describe_column(feats[i])[0]} for i in order],
            "dependence": dep}


def local_explanation(model: Pipeline, key: str, row: pd.DataFrame, k: int = 8) -> dict:
    """Per-district waterfall: top-k contributions to the prediction. Trees: SHAP; others: occlusion vs training median."""
    if is_tree(key):
        sv, base = shap_values(model, row)
        c = sv[0]
        items = sorted(zip(row.columns, c, row.iloc[0].values), key=lambda t: -abs(t[1]))[:k]
        return {"base": base, "items": [{"feature": f, "contribution": float(v), "value": None if not np.isfinite(x) else float(x),
                                         "description": D.describe_column(f)[0]} for f, v, x in items], "method": "TreeSHAP"}
    P = D.labelled()
    med = P[row.columns].median()
    p0 = model.predict_proba(row)[:, 1][0] if hasattr(model, "predict_proba") else float(model.predict(row)[0])
    contrib = []
    for c in row.columns:
        r2 = row.copy()
        r2[c] = med[c]
        p1 = model.predict_proba(r2)[:, 1][0] if hasattr(model, "predict_proba") else float(model.predict(r2)[0])
        contrib.append((c, p0 - p1, row.iloc[0][c]))
    items = sorted(contrib, key=lambda t: -abs(t[1]))[:k]
    return {"base": None, "items": [{"feature": f, "contribution": float(v), "value": None if not np.isfinite(x) else float(x),
                                     "description": D.describe_column(f)[0]} for f, v, x in items], "method": "occlusion vs median"}
