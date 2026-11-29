"""Step 5: regression ladder (yield anomaly) and classifier ladder (crop failure) with forward-chaining validation.

Protocol (no future data ever used):
  * Hyper-parameters tuned on years <= 2004 only: train on years < v, validate on v, for v in 2002, 2003, 2004.
  * Decision threshold for each classifier chosen on the same inner validation predictions (max F2: recall-weighted).
  * Outer test: for each year t = 2005..2015, train on 1997..t-1 and predict t. Metrics pooled over 2005-2015.
Outputs: outputs/*.csv (tables), data/processed/predictions.csv
"""
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, RandomForestClassifier, RandomForestRegressor, StackingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, fbeta_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"
OUT.mkdir(exist_ok=True)
TEST_YEARS = list(range(2005, 2016))
INNER_VAL = [2002, 2003, 2004]
SEED = 42

STRESS = ["rain", "rainy_days", "heavy_rain_days", "dry_spell", "tmax", "tmin", "heat_days", "warm_nights", "gdd"]


def feature_sets(cols):
    ctx = ["lag_anom", "irrig_lag"] + [c for c in cols if c.startswith("zone_")]
    def stage(sts, speis):
        return [f"{s}_{v}" for s in sts for v in STRESS] + speis
    full = stage(["pre", "early", "mid", "late"], ["pre_spei", "early_spei", "mid_spei", "late_spei", "cum_mid_spei", "season_spei"])
    mid = stage(["pre", "early", "mid"], ["pre_spei", "early_spei", "mid_spei", "cum_mid_spei"])
    avg = [c for c in cols if c.startswith("avg_")]
    return {"FULL": full + ctx, "MID": mid + ctx, "AVG": avg + ctx, "AVG+FULL": avg + full + ctx,
            "FULL_noctx": full}


def load():
    f = pd.read_csv(PROC / "features.csv")
    y = pd.read_csv(PROC / "rice_yield.csv").sort_values(["dist_code", "year"])
    y["lag_anom"] = y.groupby("dist_code").anomaly_pct.shift(1)
    y["irrig_lag"] = y.groupby("dist_code").irrig_share.shift(1)
    z = pd.read_csv(PROC / "zones.csv")[["dist_code", "zone"]]
    d = y.merge(f, on=["dist_code", "year"]).merge(z, on="dist_code", how="left")
    d = d[d.anomaly_pct.notna()].copy()
    for k in sorted(d.zone.dropna().unique()):
        d[f"zone_{int(k)}"] = (d.zone == k).astype(int)
    d["failure"] = d.failure.astype(int)
    return d.reset_index(drop=True)


def pipe(model, scale=True):
    steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else []) + [model]
    return make_pipeline(*steps)


def reg_models():
    xgb = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=SEED, n_jobs=4, tree_method="hist")
    return {
        "Linear regression": (pipe(LinearRegression()), {}),
        "Polynomial (deg 2) + Ridge": (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                     PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge()),
                                       {"ridge__alpha": [300, 1000, 3000]}),
        "Ridge": (pipe(Ridge()), {"ridge__alpha": [1, 10, 100, 300]}),
        "Lasso": (pipe(Lasso(max_iter=5000)), {"lasso__alpha": [0.1, 0.3, 1, 2]}),
        "Elastic Net": (pipe(ElasticNet(max_iter=5000)), {"elasticnet__alpha": [0.3, 1, 2], "elasticnet__l1_ratio": [0.2, 0.5, 0.8]}),
        "KNN": (pipe(KNeighborsRegressor()), {"kneighborsregressor__n_neighbors": [25, 50, 100]}),
        "Decision tree": (pipe(DecisionTreeRegressor(random_state=SEED), False),
                          {"decisiontreeregressor__max_depth": [3, 5, 7], "decisiontreeregressor__min_samples_leaf": [30, 80]}),
        "SVR (RBF)": (pipe(SVR()), {"svr__C": [3, 10, 30], "svr__epsilon": [2, 5]}),
        "Random forest": (pipe(RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=SEED, n_jobs=4), False),
                          {"randomforestregressor__max_depth": [8, 14], "randomforestregressor__min_samples_leaf": [5, 20]}),
        "XGBoost": (XGBRegressor(**xgb), {"n_estimators": [200, 400], "max_depth": [3, 5], "learning_rate": [0.03, 0.06]}),
    }


def clf_models(pos_weight):
    xgb = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=SEED, n_jobs=4,
               tree_method="hist", scale_pos_weight=pos_weight, eval_metric="logloss")
    return {
        "Logistic regression": (pipe(LogisticRegression(class_weight="balanced", max_iter=3000)),
                                {"logisticregression__C": [0.01, 0.1, 1]}),
        "Naive Bayes": (pipe(GaussianNB()), {}),
        "KNN": (pipe(KNeighborsClassifier(weights="distance")), {"kneighborsclassifier__n_neighbors": [25, 50, 100]}),
        "Decision tree": (pipe(DecisionTreeClassifier(class_weight="balanced", random_state=SEED), False),
                          {"decisiontreeclassifier__max_depth": [3, 5, 7], "decisiontreeclassifier__min_samples_leaf": [30, 80]}),
        "SVM (RBF)": (pipe(SVC(class_weight="balanced", probability=True, random_state=SEED)), {"svc__C": [0.3, 1, 3]}),
        "Random forest": (pipe(RandomForestClassifier(n_estimators=400, max_features=0.33, class_weight="balanced_subsample",
                                                      random_state=SEED, n_jobs=4), False),
                          {"randomforestclassifier__max_depth": [8, 14], "randomforestclassifier__min_samples_leaf": [5, 20]}),
        "AdaBoost": (pipe(AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), random_state=SEED), False),
                     {"adaboostclassifier__n_estimators": [100, 300], "adaboostclassifier__learning_rate": [0.05, 0.2]}),
        "XGBoost": (XGBClassifier(**xgb), {"n_estimators": [200, 400], "max_depth": [3, 5], "learning_rate": [0.03, 0.06]}),
    }


def grid(params):
    keys = list(params)
    return [dict(zip(keys, v)) for v in itertools.product(*params.values())] or [{}]


def inner_predict(model, d, cols, task):
    """Forward-chaining predictions on the tuning years (<= 2004)."""
    ys, ps = [], []
    for v in INNER_VAL:
        tr, va = d[d.year < v], d[d.year == v]
        m = clone(model).fit(tr[cols], tr[task])
        ps.append(m.predict_proba(va[cols])[:, 1] if task == "failure" else m.predict(va[cols]))
        ys.append(va[task].values)
    return np.concatenate(ys), np.concatenate(ps)


def tune(model, params, d, cols, task):
    best = None
    for p in grid(params):
        m = clone(model).set_params(**p)
        y, pr = inner_predict(m, d, cols, task)
        score = average_precision_score(y, pr) if task == "failure" else -np.sqrt(mean_squared_error(y, pr))
        if best is None or score > best[0]:
            best = (score, p, y, pr)
    return best


def best_threshold(y, p, beta=2.0):
    ts = np.unique(np.quantile(p, np.linspace(0.30, 0.99, 140)))
    return float(max(ts, key=lambda t: fbeta_score(y, p >= t, beta=beta, zero_division=0)))


def outer(model, d, cols, task):
    preds = np.full(len(d), np.nan)
    for t in TEST_YEARS:
        tr, te = d[d.year < t], d[d.year == t]
        m = clone(model).fit(tr[cols], tr[task])
        preds[te.index] = m.predict_proba(te[cols])[:, 1] if task == "failure" else m.predict(te[cols])
    return preds


def reg_metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)), "R2": r2_score(y, p)}


def clf_metrics(y, p, thr):
    yh = p >= thr
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Recall": recall_score(y, yh),
            "Precision": precision_score(y, yh, zero_division=0), "F1": f1_score(y, yh), "Threshold": thr}


def main():
    d = load()
    fs = feature_sets(d.columns)
    test = d.year.isin(TEST_YEARS)
    tune_d = d[d.year <= 2004]
    print(f"rows {len(d)}, test rows {test.sum()}, failure rate test {d.failure[test].mean():.3f}")
    pred = d[["dist_code", "year", "state", "district", "yield_kgha", "ref_kgha", "anomaly_pct", "failure"]].copy()
    chosen = {}

    # ---------- regression ladder (FULL features) ----------
    cols = fs["FULL"]; yt = d.anomaly_pct[test]
    rows = [{"Model": "Reference-yield baseline (anomaly = 0)", **reg_metrics(yt, np.zeros(test.sum()))},
            {"Model": "Persistence (last year's anomaly)", **reg_metrics(yt, d.lag_anom[test].fillna(0))}]
    fitted = {}
    for name, (m, params) in reg_models().items():
        _, p, *_ = tune(m, params, tune_d, cols, "anomaly_pct")
        fitted[name] = clone(m).set_params(**p)
        pr = outer(fitted[name], d, cols, "anomaly_pct")
        rows.append({"Model": name, **reg_metrics(yt, pr[test])}); chosen[f"reg|{name}"] = p
        print("reg", name, {k: round(v, 3) for k, v in rows[-1].items() if k != "Model"}, flush=True)
    stack = StackingRegressor([("ridge", fitted["Ridge"]), ("rf", fitted["Random forest"]), ("xgb", fitted["XGBoost"])],
                              final_estimator=LinearRegression(), cv=KFold(5, shuffle=True, random_state=SEED))
    pr = outer(stack, d, cols, "anomaly_pct"); pred["reg_stack"] = pr
    rows.append({"Model": "Stacking (Ridge + RF + XGBoost)", **reg_metrics(yt, pr[test])})
    pred["reg_xgb"] = outer(fitted["XGBoost"], d, cols, "anomaly_pct")
    reg_tab = pd.DataFrame(rows); reg_tab.round(3).to_csv(OUT / "table_regression.csv", index=False)
    print(reg_tab.round(3).to_string(index=False), flush=True)

    # ---------- classifier ladder (FULL and MID features) ----------
    pos_w = float((tune_d.failure == 0).sum() / max((tune_d.failure == 1).sum(), 1))
    yc = d.failure[test]
    rows = [{"Model": "No-skill baseline (base rate)", "Features": "-", "ROC-AUC": 0.5, "PR-AUC": yc.mean(),
             "Recall": np.nan, "Precision": np.nan, "F1": np.nan, "Threshold": np.nan}]
    for fset in ("FULL", "MID"):
        cols = fs[fset]
        for name, (m, params) in clf_models(pos_w).items():
            _, p, yv, pv = tune(m, params, tune_d, cols, "failure")
            thr = best_threshold(yv, pv)
            pr = outer(clone(m).set_params(**p), d, cols, "failure")
            rows.append({"Model": name, "Features": "Full season" if fset == "FULL" else "Mid-season", **clf_metrics(yc, pr[test], thr)})
            chosen[f"clf|{fset}|{name}"] = {**p, "threshold": thr}
            if name == "XGBoost":
                pred[f"p_fail_{fset.lower()}"] = pr
            if name == "Logistic regression":
                pred[f"p_fail_lr_{fset.lower()}"] = pr
            print("clf", fset, name, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
    clf_tab = pd.DataFrame(rows); clf_tab.round(3).to_csv(OUT / "table_classification.csv", index=False)

    # ---------- ablation: what the stress features add (XGBoost + logistic regression) ----------
    rows = []
    for fset in ("AVG", "FULL_noctx", "FULL", "AVG+FULL"):
        cols = fs[fset]
        for name in ("Logistic regression", "XGBoost"):
            m, params = clf_models(pos_w)[name]
            _, p, yv, pv = tune(m, params, tune_d, cols, "failure")
            pr = outer(clone(m).set_params(**p), d, cols, "failure")
            mr, prr = reg_models()["XGBoost"] if name == "XGBoost" else reg_models()["Ridge"]
            _, pp, *_ = tune(mr, prr, tune_d, cols, "anomaly_pct")
            rr = outer(clone(mr).set_params(**pp), d, cols, "anomaly_pct")
            rows.append({"Feature set": fset, "Model": name, "ROC-AUC": roc_auc_score(yc, pr[test]),
                         "PR-AUC": average_precision_score(yc, pr[test]),
                         "Anomaly RMSE": np.sqrt(mean_squared_error(yt, rr[test])), "Anomaly R2": r2_score(yt, rr[test])})
            print("abl", rows[-1], flush=True)
    pd.DataFrame(rows).round(3).to_csv(OUT / "table_ablation.csv", index=False)

    pred.to_csv(PROC / "predictions.csv", index=False)
    json.dump(chosen, open(OUT / "chosen_hyperparameters.json", "w"), indent=1, default=str)
    print(clf_tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
