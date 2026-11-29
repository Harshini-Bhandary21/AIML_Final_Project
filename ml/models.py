"""Model registry: every algorithm the Train Lab can use, with parameter ranges and the maths behind it.

`build_model(key, params, seed)` returns a scikit-learn compatible estimator wrapped in an imputer (and a scaler for
models that need one), so any model can be trained on the panel that contains missing values.
"""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
                              StackingClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# A parameter spec: {"name", "type": int|float|cat, "min", "max", "default", "log": bool, "choices": [...]}
def P(name, typ, default, lo=None, hi=None, log=False, choices=None):
    typ = typ.__name__ if isinstance(typ, type) else typ        # store "int" / "float" / "cat" so the spec is JSON-safe
    return {"name": name, "type": typ, "default": default, "min": lo, "max": hi, "log": log, "choices": choices}

REGISTRY: dict[str, dict[str, Any]] = {
    # ---------------- classification ----------------
    "logreg": dict(task="clf", label="Logistic Regression", family="Linear", scale=True, math="logreg",
                   params=[P("C", float, 1.0, 0.001, 100, True), P("penalty", "cat", "l2", choices=["l2", "l1"])]),
    "nb": dict(task="clf", label="Gaussian Naive Bayes", family="Probabilistic", scale=False, math="nb",
               params=[P("var_smoothing", float, 1e-9, 1e-12, 1e-3, True)]),
    "knn_clf": dict(task="clf", label="k-Nearest Neighbours", family="Instance-based", scale=True, math="knn",
                    params=[P("n_neighbors", int, 25, 3, 101), P("weights", "cat", "distance", choices=["uniform", "distance"])]),
    "svm_clf": dict(task="clf", label="SVM (RBF kernel)", family="Kernel", scale=True, math="svm",
                    params=[P("C", float, 1.0, 0.01, 100, True), P("gamma", float, 0.01, 1e-4, 1.0, True)]),
    "dt_clf": dict(task="clf", label="Decision Tree", family="Tree", scale=False, math="tree",
                   params=[P("max_depth", int, 5, 2, 20), P("min_samples_leaf", int, 20, 1, 100),
                           P("criterion", "cat", "gini", choices=["gini", "entropy"])]),
    "rf_clf": dict(task="clf", label="Random Forest", family="Ensemble (bagging)", scale=False, math="rf",
                   params=[P("n_estimators", int, 300, 50, 600), P("min_samples_leaf", int, 10, 1, 50),
                           P("max_features", float, 0.2, 0.05, 1.0), P("max_depth", int, 0, 0, 30)]),
    "et_clf": dict(task="clf", label="Extra Trees", family="Ensemble (bagging)", scale=False, math="rf",
                   params=[P("n_estimators", int, 300, 50, 600), P("min_samples_leaf", int, 10, 1, 50),
                           P("max_features", float, 0.3, 0.05, 1.0)]),
    "gb_clf": dict(task="clf", label="Gradient Boosting", family="Ensemble (boosting)", scale=False, math="gb",
                   params=[P("n_estimators", int, 200, 50, 500), P("learning_rate", float, 0.05, 0.005, 0.5, True),
                           P("max_depth", int, 3, 1, 8), P("subsample", float, 0.8, 0.4, 1.0)]),
    "xgb_clf": dict(task="clf", label="XGBoost", family="Ensemble (boosting)", scale=False, math="gb",
                    params=[P("n_estimators", int, 300, 50, 600), P("learning_rate", float, 0.05, 0.005, 0.5, True),
                            P("max_depth", int, 3, 1, 8), P("subsample", float, 0.8, 0.4, 1.0),
                            P("colsample_bytree", float, 0.6, 0.2, 1.0), P("reg_lambda", float, 5.0, 0.1, 50, True)]),
    "lgb_clf": dict(task="clf", label="LightGBM", family="Ensemble (boosting)", scale=False, math="gb",
                    params=[P("n_estimators", int, 300, 50, 600), P("learning_rate", float, 0.05, 0.005, 0.5, True),
                            P("num_leaves", int, 15, 4, 64), P("min_child_samples", int, 40, 5, 150),
                            P("colsample_bytree", float, 0.6, 0.2, 1.0), P("reg_lambda", float, 5.0, 0.1, 50, True)]),
    "mlp_clf": dict(task="clf", label="Neural Network (MLP)", family="Neural", scale=True, math="mlp",
                    params=[P("hidden", int, 32, 8, 128), P("alpha", float, 0.01, 1e-5, 1.0, True)]),
    "voting_clf": dict(task="clf", label="Voting (LogReg + RF + LightGBM)", family="Ensemble (voting)", scale=True, math="voting",
                       params=[]),
    "stack_clf": dict(task="clf", label="Stacking (LogReg + RF + LightGBM → LogReg)", family="Ensemble (stacking)", scale=True,
                      math="stacking", params=[]),
    # ---------------- regression (target: yield anomaly %) ----------------
    "linreg": dict(task="reg", label="Linear Regression", family="Linear", scale=True, math="linreg", params=[]),
    "ridge": dict(task="reg", label="Ridge", family="Linear", scale=True, math="ridge", params=[P("alpha", float, 10.0, 0.01, 1000, True)]),
    "lasso": dict(task="reg", label="Lasso", family="Linear", scale=True, math="lasso", params=[P("alpha", float, 0.1, 0.001, 10, True)]),
    "enet": dict(task="reg", label="Elastic Net", family="Linear", scale=True, math="enet",
                 params=[P("alpha", float, 0.1, 0.001, 10, True), P("l1_ratio", float, 0.5, 0.05, 0.95)]),
    "knn_reg": dict(task="reg", label="k-Nearest Neighbours", family="Instance-based", scale=True, math="knn",
                    params=[P("n_neighbors", int, 25, 3, 101)]),
    "svm_reg": dict(task="reg", label="SVR (RBF kernel)", family="Kernel", scale=True, math="svm",
                    params=[P("C", float, 10.0, 0.1, 100, True), P("gamma", float, 0.01, 1e-4, 1.0, True)]),
    "dt_reg": dict(task="reg", label="Decision Tree", family="Tree", scale=False, math="tree",
                   params=[P("max_depth", int, 5, 2, 20), P("min_samples_leaf", int, 20, 1, 100)]),
    "rf_reg": dict(task="reg", label="Random Forest", family="Ensemble (bagging)", scale=False, math="rf",
                   params=[P("n_estimators", int, 300, 50, 600), P("min_samples_leaf", int, 10, 1, 50),
                           P("max_features", float, 0.33, 0.05, 1.0)]),
    "et_reg": dict(task="reg", label="Extra Trees", family="Ensemble (bagging)", scale=False, math="rf",
                   params=[P("n_estimators", int, 300, 50, 600), P("min_samples_leaf", int, 10, 1, 50),
                           P("max_features", float, 0.33, 0.05, 1.0)]),
    "gb_reg": dict(task="reg", label="Gradient Boosting", family="Ensemble (boosting)", scale=False, math="gb",
                   params=[P("n_estimators", int, 200, 50, 500), P("learning_rate", float, 0.05, 0.005, 0.5, True),
                           P("max_depth", int, 3, 1, 8), P("subsample", float, 0.8, 0.4, 1.0)]),
    "xgb_reg": dict(task="reg", label="XGBoost", family="Ensemble (boosting)", scale=False, math="gb",
                    params=[P("n_estimators", int, 300, 50, 600), P("learning_rate", float, 0.05, 0.005, 0.5, True),
                            P("max_depth", int, 3, 1, 8), P("subsample", float, 0.8, 0.4, 1.0),
                            P("colsample_bytree", float, 0.6, 0.2, 1.0), P("reg_lambda", float, 5.0, 0.1, 50, True)]),
    "lgb_reg": dict(task="reg", label="LightGBM", family="Ensemble (boosting)", scale=False, math="gb",
                    params=[P("n_estimators", int, 300, 50, 600), P("learning_rate", float, 0.05, 0.005, 0.5, True),
                            P("num_leaves", int, 15, 4, 64), P("min_child_samples", int, 40, 5, 150),
                            P("colsample_bytree", float, 0.6, 0.2, 1.0), P("reg_lambda", float, 5.0, 0.1, 50, True)]),
    "mlp_reg": dict(task="reg", label="Neural Network (MLP)", family="Neural", scale=True, math="mlp",
                    params=[P("hidden", int, 32, 8, 128), P("alpha", float, 0.01, 1e-5, 1.0, True)]),
}


def defaults(key: str) -> dict[str, Any]:
    return {p["name"]: p["default"] for p in REGISTRY[key]["params"]}


def _core(key: str, p: dict, seed: int, class_weight: str | None):
    """Build the bare estimator (no imputer/scaler)."""
    n_jobs = 2
    cw = class_weight
    if key == "logreg":
        l1 = p["penalty"] == "l1"        # l1_ratio replaces the deprecated `penalty` argument (0 = ridge, 1 = lasso)
        return LogisticRegression(C=p["C"], l1_ratio=1.0 if l1 else 0.0, solver="liblinear" if l1 else "lbfgs",
                                  max_iter=2000, class_weight=cw, random_state=seed)
    if key == "nb":
        return GaussianNB(var_smoothing=p["var_smoothing"])
    if key == "knn_clf":
        return KNeighborsClassifier(n_neighbors=int(p["n_neighbors"]), weights=p["weights"], n_jobs=n_jobs)
    if key == "svm_clf":
        return SVC(C=p["C"], gamma=p["gamma"], probability=True, class_weight=cw, random_state=seed)
    if key == "dt_clf":
        return DecisionTreeClassifier(max_depth=int(p["max_depth"]), min_samples_leaf=int(p["min_samples_leaf"]),
                                      criterion=p["criterion"], class_weight=cw, random_state=seed)
    if key in ("rf_clf", "et_clf"):
        cls = RandomForestClassifier if key == "rf_clf" else ExtraTreesClassifier
        md = int(p.get("max_depth", 0)) or None
        return cls(n_estimators=int(p["n_estimators"]), min_samples_leaf=int(p["min_samples_leaf"]),
                   max_features=p["max_features"], max_depth=md, class_weight=cw, n_jobs=n_jobs, random_state=seed)
    if key == "gb_clf":
        return GradientBoostingClassifier(n_estimators=int(p["n_estimators"]), learning_rate=p["learning_rate"],
                                          max_depth=int(p["max_depth"]), subsample=p["subsample"], random_state=seed)
    if key == "xgb_clf":
        return xgb.XGBClassifier(n_estimators=int(p["n_estimators"]), learning_rate=p["learning_rate"], max_depth=int(p["max_depth"]),
                                 subsample=p["subsample"], colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
                                 n_jobs=n_jobs, random_state=seed, eval_metric="logloss", verbosity=0)
    if key == "lgb_clf":
        return lgb.LGBMClassifier(n_estimators=int(p["n_estimators"]), learning_rate=p["learning_rate"], num_leaves=int(p["num_leaves"]),
                                  min_child_samples=int(p["min_child_samples"]), colsample_bytree=p["colsample_bytree"],
                                  reg_lambda=p["reg_lambda"], subsample=0.8, subsample_freq=1, class_weight=cw, n_jobs=n_jobs,
                                  random_state=seed, verbose=-1)
    if key == "mlp_clf":
        return MLPClassifier(hidden_layer_sizes=(int(p["hidden"]), int(p["hidden"]) // 2), alpha=p["alpha"], max_iter=300,
                             early_stopping=True, random_state=seed)
    if key in ("voting_clf", "stack_clf"):
        base = [("lr", make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight=cw))),
                ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=10, max_features=0.2, class_weight=cw, n_jobs=n_jobs, random_state=seed)),
                ("lgb", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, colsample_bytree=0.6,
                                           reg_lambda=5.0, n_jobs=n_jobs, random_state=seed, verbose=-1))]
        if key == "voting_clf":
            return VotingClassifier(base, voting="soft")
        return StackingClassifier(base, final_estimator=LogisticRegression(max_iter=1000), cv=3, stack_method="predict_proba")
    # ---- regression ----
    if key == "linreg":
        return LinearRegression()
    if key == "ridge":
        return Ridge(alpha=p["alpha"])
    if key == "lasso":
        return Lasso(alpha=p["alpha"], max_iter=5000)
    if key == "enet":
        return ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=5000)
    if key == "knn_reg":
        return KNeighborsRegressor(n_neighbors=int(p["n_neighbors"]), n_jobs=n_jobs)
    if key == "svm_reg":
        return SVR(C=p["C"], gamma=p["gamma"])
    if key == "dt_reg":
        return DecisionTreeRegressor(max_depth=int(p["max_depth"]), min_samples_leaf=int(p["min_samples_leaf"]), random_state=seed)
    if key in ("rf_reg", "et_reg"):
        cls = RandomForestRegressor if key == "rf_reg" else ExtraTreesRegressor
        return cls(n_estimators=int(p["n_estimators"]), min_samples_leaf=int(p["min_samples_leaf"]), max_features=p["max_features"],
                   n_jobs=n_jobs, random_state=seed)
    if key == "gb_reg":
        return GradientBoostingRegressor(n_estimators=int(p["n_estimators"]), learning_rate=p["learning_rate"], max_depth=int(p["max_depth"]),
                                         subsample=p["subsample"], loss="huber", random_state=seed)
    if key == "xgb_reg":
        return xgb.XGBRegressor(n_estimators=int(p["n_estimators"]), learning_rate=p["learning_rate"], max_depth=int(p["max_depth"]),
                                subsample=p["subsample"], colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
                                n_jobs=n_jobs, random_state=seed, verbosity=0)
    if key == "lgb_reg":
        return lgb.LGBMRegressor(n_estimators=int(p["n_estimators"]), learning_rate=p["learning_rate"], num_leaves=int(p["num_leaves"]),
                                 min_child_samples=int(p["min_child_samples"]), colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
                                 subsample=0.8, subsample_freq=1, objective="huber", alpha=15.0, n_jobs=n_jobs, random_state=seed, verbose=-1)
    if key == "mlp_reg":
        return MLPRegressor(hidden_layer_sizes=(int(p["hidden"]), int(p["hidden"]) // 2), alpha=p["alpha"], max_iter=300,
                            early_stopping=True, random_state=seed)
    raise KeyError(key)


def build_model(key: str, params: dict | None = None, seed: int = 42, class_weight: str | None = None):
    """Estimator for `key`: median imputer (+ standard scaler where the maths needs scaled inputs) + the algorithm."""
    spec = REGISTRY[key]
    p = {**defaults(key), **(params or {})}
    steps = [SimpleImputer(strategy="median")]
    if spec["scale"]:
        steps.append(StandardScaler())
    steps.append(_core(key, p, seed, class_weight))
    return make_pipeline(*steps)


def catalogue() -> list[dict]:
    """JSON-friendly description for the UI (param sliders, labels, maths key)."""
    return [{"key": k, **{kk: vv for kk, vv in v.items()}} for k, v in REGISTRY.items()]
