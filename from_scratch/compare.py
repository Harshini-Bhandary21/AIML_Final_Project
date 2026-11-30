"""Check every from-scratch model against the library model the app uses, on the REAL project data.

    cd app && .venv/bin/python -m from_scratch.compare            # all models
    cd app && .venv/bin/python -m from_scratch.compare --only rf logreg

Same split as the app: train on years <= 2015, test on the unseen years 2016-2021; same hyper-parameters (the app defaults).
The library column is scikit-learn.  Tiny differences are expected (random numbers, tie-breaking,
histogram binning, the SVM kernel approximation) - the point is that the from-scratch maths lands in the same place.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from ml import config as C, data as D
from ml.models import build_model, defaults
from ml.cv import predict as lib_predict
from . import (ExtraTrees, GaussianNB, GradientBoosting, KNNClassifier, KNNRegressor, Lasso, ElasticNet, LinearRegression,
               LogisticRegression, DecisionTree, Pipeline, PolynomialRegression, RandomForest, Ridge, SimpleImputer, StackingClassifier,
               StandardScaler, SVC, SVR, clf_scores, reg_scores)


def scratch(key: str, p: dict):
    """The from-scratch twin of registry key `key` with the same parameters."""
    md = int(p.get("max_depth", 0)) or None
    t = {
        "logreg": lambda: LogisticRegression(p["C"], p["penalty"]),
        "nb": lambda: GaussianNB(p["var_smoothing"]),
        "knn_clf": lambda: KNNClassifier(int(p["n_neighbors"]), p["weights"]),
        "svm_clf": lambda: SVC(p["C"], p["gamma"]),
        "dt_clf": lambda: DecisionTree("clf", p["criterion"], int(p["max_depth"]), int(p["min_samples_leaf"])),
        "rf_clf": lambda: RandomForest("clf", int(p["n_estimators"]), md, int(p["min_samples_leaf"]), p["max_features"]),
        "et_clf": lambda: ExtraTrees("clf", int(p["n_estimators"]), None, int(p["min_samples_leaf"]), p["max_features"]),
        "gb_clf": lambda: GradientBoosting("clf", int(p["n_estimators"]), p["learning_rate"], int(p["max_depth"]), p["subsample"]),
        "stack_clf": lambda: StackingClassifier(lambda: [Pipeline(StandardScaler(), LogisticRegression(0.3)), RandomForest("clf", 200, None, 10, 0.2),
                                                         GradientBoosting("clf", 150, 0.05, 3, 0.8)]),
        "linreg": lambda: LinearRegression(),
        "ridge": lambda: Ridge(p["alpha"]),
        "lasso": lambda: Lasso(p["alpha"]),
        "enet": lambda: ElasticNet(p["alpha"], p["l1_ratio"]),
        "poly_reg": lambda: PolynomialRegression(int(p["degree"]), int(p["top_k"]), p["alpha"], p["interaction_only"] == "yes"),
        "knn_reg": lambda: KNNRegressor(int(p["n_neighbors"])),
        "svm_reg": lambda: SVR(p["C"], p["gamma"]),
        "dt_reg": lambda: DecisionTree("reg", None, int(p["max_depth"]), int(p["min_samples_leaf"])),
        "rf_reg": lambda: RandomForest("reg", int(p["n_estimators"]), None, int(p["min_samples_leaf"]), p["max_features"]),
        "et_reg": lambda: ExtraTrees("reg", int(p["n_estimators"]), None, int(p["min_samples_leaf"]), p["max_features"]),
        "gb_reg": lambda: GradientBoosting("reg", int(p["n_estimators"]), p["learning_rate"], int(p["max_depth"]), p["subsample"], "huber"),
    }
    return t[key]()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    from ml.models import REGISTRY
    P = D.labelled(); feats = D.default_features()
    tr, te = P[P.year <= 2015].reset_index(drop=True), P[(P.year > 2015) & (P.year <= C.LAST_LABEL_YEAR)].reset_index(drop=True)
    print(f"train {len(tr)} rows (<=2015), unseen test {len(te)} rows, {len(feats)} features\n")
    rows = []
    for key, spec in REGISTRY.items():
        if a.only and key not in a.only and not any(o == key.split("_")[0] for o in a.only):
            continue
        task = spec["task"]; ycol = "failure" if task == "clf" else "anomaly_pct"
        ytr = tr[ycol].astype(int).values if task == "clf" else tr[ycol].values
        yte = te[ycol].astype(int).values if task == "clf" else te[ycol].values
        p = defaults(key)
        t0 = time.time(); lib = build_model(key, p, 42, None).fit(tr[feats], ytr); t_lib = time.time() - t0
        s_lib = (clf_scores if task == "clf" else reg_scores)(yte, lib_predict(lib, te[feats], task))
        steps = [SimpleImputer()] + ([StandardScaler()] if spec["scale"] else []) + [scratch(key, p)]
        t0 = time.time(); me = Pipeline(*steps).fit(tr[feats].values, ytr); t_me = time.time() - t0
        pr = me.predict_proba(te[feats].values)[:, 1] if task == "clf" else me.predict(te[feats].values)
        s_me = (clf_scores if task == "clf" else reg_scores)(yte, pr)
        m = "PR_AUC" if task == "clf" else "RMSE"
        rows.append((task, spec["label"], s_lib[m], s_me[m], t_lib, t_me, m))
        print(f"{task:3s} {spec['label'][:38]:38s} {m:6s} library {s_lib[m]:8.4f} | scratch {s_me[m]:8.4f} | diff {s_me[m]-s_lib[m]:+.4f} | {t_lib:5.1f}s vs {t_me:5.1f}s", flush=True)
    return rows


if __name__ == "__main__":
    main()
