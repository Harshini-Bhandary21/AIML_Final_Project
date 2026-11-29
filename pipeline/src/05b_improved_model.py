"""Step 5b: improved mid-season failure model (same leakage rules as step 5).

New feature groups (all available by 15 September, all computed from past years or same-season weather only):
  A. District history   - failure rate and anomaly volatility in all earlier years, anomaly two years back,
                          last yield relative to the PMFBY reference, 5-year growth of the reference, last rice area.
  B. Weather anomalies  - stage weather as z-scores against the district's own 1990-2004 climate.
  C. State context      - same-season state mean SPEI and share of the state's districts in drought (SPEI <= -1),
                          state means of the weather anomalies, and the state's mean yield anomaly last year.
Model: random forest tuned on years <= 2004 (inner forward-chaining 2002-2004, PR-AUC); every test year 2005-2015 is
predicted by a model trained only on earlier years. For the advisory the forest is fitted without class re-weighting so
its probabilities stay calibrated, and the same fixed cut-offs as step 6 are used (Amber >= 0.20, Red >= 0.40).

Outputs: outputs/table_improved.csv, outputs/table_advisory_levels_improved.csv, outputs/table_by_year_improved.csv,
         outputs/advisory_2015_improved.csv, outputs/shap_importance_improved.csv (permutation-free: impurity importance)
"""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"


def mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


M, EX = mod("05_models"), mod("06_explain")
REF = (1990, 2004)
ZBASE = ["pre_rain", "early_rain", "mid_rain", "early_dry_spell", "mid_dry_spell", "early_heat_days", "mid_heat_days",
         "mid_tmax", "mid_rainy_days", "cum_mid_wbal"]


def build():
    d = M.load().sort_values(["dist_code", "year"]).reset_index(drop=True)
    y = pd.read_csv(PROC / "rice_yield.csv").sort_values(["dist_code", "year"])
    f = pd.read_csv(PROC / "features.csv")
    st = y.drop_duplicates("dist_code").set_index("dist_code").state
    g = y.groupby("dist_code")
    # A. district history (shift(1) => strictly earlier years)
    y["lag2_anom"] = g.anomaly_pct.shift(2)
    y["hist_fail"] = g.failure.transform(lambda s: s.astype(float).shift(1).expanding().mean())
    y["hist_sd"] = g.anomaly_pct.transform(lambda s: s.shift(1).expanding(min_periods=3).std())
    y["lag_yield_rel"] = g.yield_kgha.shift(1) / y.ref_kgha
    y["ref_growth"] = y.ref_kgha / g.ref_kgha.shift(5)
    y["log_area"] = np.log1p(g.area_kha.shift(1))
    A = ["lag2_anom", "hist_fail", "hist_sd", "lag_yield_rel", "ref_growth", "log_area"]
    d = d.merge(y[["dist_code", "year"] + A], on=["dist_code", "year"], how="left")
    # B. weather anomalies against the district's 1990-2004 climate
    ref = f[f.year.between(*REF)].groupby("dist_code")[ZBASE].agg(["mean", "std"])
    for c in ZBASE:
        if c not in d: d = d.merge(f[["dist_code", "year", c]], on=["dist_code", "year"], how="left")
        d["z_" + c] = (d[c] - d.dist_code.map(ref[(c, "mean")])) / d.dist_code.map(ref[(c, "std")]).replace(0, np.nan)
    B = ["z_" + c for c in ZBASE]
    # C. same-season state context (weather) + state's mean anomaly last year (yields, past only)
    d["state"] = d.dist_code.map(st)
    fa = f.assign(state=f.dist_code.map(st))
    C = []
    for c in ["cum_mid_spei", "mid_spei"]:
        d = d.merge(fa.groupby(["state", "year"])[c].mean().rename("st_" + c), on=["state", "year"], how="left")
        d = d.merge(fa.assign(x=(fa[c] <= -1).astype(float)).groupby(["state", "year"]).x.mean().rename("st_dry_" + c),
                    on=["state", "year"], how="left")
        C += ["st_" + c, "st_dry_" + c]
    for c in ["z_mid_rain", "z_early_rain", "z_mid_dry_spell", "z_mid_heat_days", "z_cum_mid_wbal"]:
        d["st_" + c] = d.groupby(["state", "year"])[c].transform("mean"); C.append("st_" + c)
    sl = y.assign(state=y.dist_code.map(st)).groupby(["state", "year"]).anomaly_pct.mean().rename("st_lag_anom").reset_index()
    sl["year"] += 1
    d = d.merge(sl, on=["state", "year"], how="left"); C.append("st_lag_anom")
    d = d.reset_index(drop=True)
    return d, A, B, C


def rf(weighted):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample" if weighted else None,
                                                random_state=M.SEED, n_jobs=-1))


GRID = {"randomforestclassifier__min_samples_leaf": [10, 20, 40], "randomforestclassifier__max_features": [0.2, 0.33]}


def main():
    d, A, B, C = build()
    cols = M.feature_sets(d.columns)["MID"] + A + B + C
    tune_d = d[d.year <= 2004]
    test = d.year.isin(M.TEST_YEARS)
    yt = d.failure[test]
    rows, res = [], {}
    for name, weighted in [("Random forest + history/anomaly/state features", True),
                           ("Same, calibrated (no re-weighting) - used for advisory", False)]:
        score, p, yv, pv = M.tune(rf(weighted), GRID, tune_d, cols, "failure")
        thr = M.best_threshold(yv, pv)
        model = clone(rf(weighted)).set_params(**p)
        pr = M.outer(model, d, cols, "failure")
        pt = pr[test]; yh = pt >= thr
        rows.append({"Model": name, "Features": "Mid-season", "ROC-AUC": roc_auc_score(yt, pt),
                     "PR-AUC": average_precision_score(yt, pt), "Recall": recall_score(yt, yh),
                     "Precision": precision_score(yt, yh), "F1": f1_score(yt, yh), "Threshold": thr,
                     "params": json.dumps({k.split("__")[1]: v for k, v in p.items()})})
        res[weighted] = pr
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(3).to_csv(OUT / "table_improved.csv", index=False)

    # advisory from the calibrated forest, same fixed cut-offs as step 6
    p = res[False]
    d["p_imp"] = p
    t = d[test].copy()
    t["risk"] = np.where(t.p_imp >= EX.RED, "Red", np.where(t.p_imp >= EX.AMBER, "Amber", "Green"))
    lv = t.groupby("risk").agg(district_years=("failure", "size"), actual_failures=("failure", "sum"))
    lv["failure_rate_in_level"] = lv.actual_failures / lv.district_years
    lv["share_of_all_failures"] = lv.actual_failures / lv.actual_failures.sum()
    lv = lv.reindex(["Red", "Amber", "Green"]).reset_index()
    lv.round(3).to_csv(OUT / "table_advisory_levels_improved.csv", index=False)
    by = t.groupby("year").apply(lambda g: pd.Series({
        "actual_failure_rate": g.failure.mean(), "flagged_red_or_amber": (g.risk != "Green").mean(),
        "recall_red_or_amber": g.failure[g.risk != "Green"].sum() / max(1, g.failure.sum())}), include_groups=False)
    by.round(3).to_csv(OUT / "table_by_year_improved.csv")
    print(lv.round(3).to_string(index=False))

    # 2015 advisories and feature importance of the final (<= 2014) calibrated forest
    yt15 = pd.read_csv(PROC / "rice_yield.csv")[["dist_code", "year", "state", "district", "anomaly_pct"]]
    a15 = t[t.year == 2015].merge(yt15, on=["dist_code", "year"], suffixes=("", "_y")).sort_values("p_imp", ascending=False)
    a15["district"] = a15.district.str.split(" / ").str[-1].str.strip()
    a15 = a15.rename(columns={"p_imp": "p_failure", "anomaly_pct_y": "actual_anomaly_pct", "failure": "actual_failure"})
    a15[["state", "district", "risk", "p_failure", "actual_anomaly_pct", "actual_failure"]].head(12).round(3).to_csv(
        OUT / "advisory_2015_improved.csv", index=False)
    _, pbest, _, _ = M.tune(rf(False), GRID, tune_d, cols, "failure")
    fm = clone(rf(False)).set_params(**pbest).fit(d.loc[d.year < 2015, cols], d.failure[d.year < 2015])
    imp = pd.Series(fm[-1].feature_importances_, index=cols).sort_values(ascending=False)
    imp.rename("importance").to_csv(OUT / "importance_improved.csv")
    print(imp.head(12).round(3).to_string())


if __name__ == "__main__":
    main()
