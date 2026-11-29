"""Step 8b: improved model (step 5b features) applied to 2016-2026, scored on official yields where they exist.

Inputs : data/processed/features.csv (1990-2015 weather features), data/processed/features_recent.csv (2016-2026, step 8),
         data/processed/rice_yield_extended.csv (ICRISAT 1990-2015 + DES APY 2016-2022, step 1b), zones.csv,
         outputs/table_improved.csv (hyper-parameters tuned on years <= 2004 in step 5b)
Protocol: every year t is predicted by a calibrated random forest trained only on labelled years < t.
          2005-2015 reproduces step 5b; 2016-2022 are scored against DES yields; 2023-2026 use the model trained on
          1990-2022. History features use exact earlier years only (missing when that year's yield is not published).
Outputs : outputs/forecast_improved_2016_2026.csv, outputs/table_improved_recent.csv,
          outputs/table_improved_recent_by_year.csv, outputs/table_improved_forecast_by_year.csv,
          outputs/shap_improved.csv
"""
import importlib.util
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"


def mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


M, EX, B5 = mod("05_models"), mod("06_explain"), mod("05b_improved_model")


def panel():
    f_old = pd.read_csv(PROC / "features.csv")
    f_new = pd.read_csv(PROC / "features_recent.csv")
    W = pd.concat([f_old, f_new[[c for c in f_new.columns if c in f_old.columns]]], ignore_index=True)
    Y = pd.read_csv(PROC / "rice_yield_extended.csv")
    meta = Y.drop_duplicates("dist_code").set_index("dist_code")[["state", "district"]]
    P = W.merge(Y[["dist_code", "year", "yield_kgha", "area_kha", "irrig_share", "anomaly_pct", "failure"]],
                on=["dist_code", "year"], how="left")
    P = P[P.dist_code.isin(meta.index)].copy()
    P["state"] = P.dist_code.map(meta.state)
    P["district"] = P.dist_code.map(meta.district).str.split(" / ").str[-1].str.strip()
    yi = Y.set_index(["dist_code", "year"])
    look = lambda col, k: pd.Series(list(zip(P.dist_code, P.year - k))).map(yi[col].to_dict()).values

    # PMFBY reference for every panel year from published yields only (best 5 of previous 7)
    ys = Y.groupby("dist_code").apply(lambda g: dict(zip(g.year, g.yield_kgha)), include_groups=False).to_dict()
    def ref(code, t):
        past = [v for yr, v in ys.get(code, {}).items() if t - 7 <= yr < t]
        return np.mean(sorted(past)[-5:]) if len(past) >= 5 else np.nan
    P["ref_t"] = [ref(c, t) for c, t in zip(P.dist_code, P.year)]
    P["lag_anom"] = look("anomaly_pct", 1)
    P["lag2_anom"] = look("anomaly_pct", 2)
    P["lag_yield_rel"] = look("yield_kgha", 1) / P.ref_t
    P["ref_growth"] = P.ref_t / [ref(c, t - 5) for c, t in zip(P.dist_code, P.year)]
    P["log_area"] = np.log1p(look("area_kha", 1))
    P["irrig_lag"] = look("irrig_share", 1)
    last_irr = Y.sort_values("year").groupby("dist_code").irrig_share.last()
    late = (P.year > 2015) & P.irrig_lag.isna()
    P.loc[late, "irrig_lag"] = P.loc[late, "dist_code"].map(last_irr)
    lab = Y.dropna(subset=["anomaly_pct"])
    hist = {c: g.sort_values("year") for c, g in lab.groupby("dist_code")}
    hf, hs = [], []
    for c, t in zip(P.dist_code, P.year):
        g = hist.get(c)
        g = g[g.year < t] if g is not None else None
        hf.append(g.failure.mean() if g is not None and len(g) else np.nan)
        hs.append(g.anomaly_pct.std() if g is not None and len(g) >= 3 else np.nan)
    P["hist_fail"], P["hist_sd"] = hf, hs
    z = pd.read_csv(PROC / "zones.csv")[["dist_code", "zone"]]
    P = P.merge(z, on="dist_code", how="left")
    for k in sorted(P.zone.dropna().unique()):
        P[f"zone_{int(k)}"] = (P.zone == k).astype(int)
    # weather anomalies vs 1990-2004 and same-season state context (all 480 districts)
    ref_c = W[W.year.between(*B5.REF)].groupby("dist_code")[B5.ZBASE].agg(["mean", "std"])
    for c in B5.ZBASE:
        P["z_" + c] = (P[c] - P.dist_code.map(ref_c[(c, "mean")])) / P.dist_code.map(ref_c[(c, "std")]).replace(0, np.nan)
    Wst = W.assign(state=W.dist_code.map(meta.state))
    for c in ["cum_mid_spei", "mid_spei"]:
        P = P.merge(Wst.groupby(["state", "year"])[c].mean().rename("st_" + c), on=["state", "year"], how="left")
        P = P.merge(Wst.assign(x=(Wst[c] <= -1).astype(float)).groupby(["state", "year"]).x.mean().rename("st_dry_" + c),
                    on=["state", "year"], how="left")
    for c in ["z_mid_rain", "z_early_rain", "z_mid_dry_spell", "z_mid_heat_days", "z_cum_mid_wbal"]:
        P["st_" + c] = P.groupby(["state", "year"])[c].transform("mean")
    sl = lab.assign(state=lab.dist_code.map(meta.state)).groupby(["state", "year"]).anomaly_pct.mean().rename("st_lag_anom").reset_index()
    sl["year"] += 1
    P = P.merge(sl, on=["state", "year"], how="left")
    return P.sort_values(["year", "dist_code"]).reset_index(drop=True), W


def columns(P):
    A = ["lag2_anom", "hist_fail", "hist_sd", "lag_yield_rel", "ref_growth", "log_area"]
    Bz = ["z_" + c for c in B5.ZBASE]
    C = ["st_cum_mid_spei", "st_dry_cum_mid_spei", "st_mid_spei", "st_dry_mid_spei", "st_z_mid_rain", "st_z_early_rain",
         "st_z_mid_dry_spell", "st_z_mid_heat_days", "st_z_cum_mid_wbal", "st_lag_anom"]
    return M.feature_sets(P.columns)["MID"] + A + Bz + C


def factors(r):
    """Plain-language risk factors present (rule-based, shown next to the probability)."""
    out = []
    add = lambda sev, txt: out.append((sev, txt))
    if r.cum_mid_spei <= -1: add(-r.cum_mid_spei, f"Drought Jun–mid Sep (SPEI {r.cum_mid_spei:.1f})")
    elif r.mid_spei <= -1: add(-r.mid_spei, f"Drought at flowering (SPEI {r.mid_spei:.1f})")
    if r.st_dry_cum_mid_spei >= 0.4: add(2 * r.st_dry_cum_mid_spei, f"Drought across {r.st_dry_cum_mid_spei:.0%} of the state")
    if r.irrig_lag < 0.4: add(1 + (0.4 - r.irrig_lag) * 3, f"Low irrigation ({r.irrig_lag:.0%})")
    if r.hist_fail >= 0.2: add(r.hist_fail * 5, f"Failed in {r.hist_fail:.0%} of past years")
    if r.lag_anom <= -10: add(-r.lag_anom / 15, f"Last year's yield {r.lag_anom:.0f}%")
    if r.z_mid_heat_days >= 1: add(r.z_mid_heat_days, f"{int(r.mid_heat_days)} heat days at flowering")
    if r.z_mid_dry_spell >= 1: add(r.z_mid_dry_spell, f"{int(r.mid_dry_spell)}-day dry spell at flowering")
    if r.z_mid_rain <= -1: add(-r.z_mid_rain, "Low rain at flowering")
    return re.sub(r"(?<![\w])-(?=\d)", "−", "; ".join(t for _, t in sorted(out, reverse=True)[:3]))


def main():
    P, W = panel()
    v2 = OUT / "final_model_v2.json"
    if v2.exists():   # round-2 model (steps 5d/5e): extra features + settings chosen on 2000-2004 validation
        cfg = json.load(open(v2))
        spec = importlib.util.spec_from_file_location("v2", Path(__file__).with_name("05d_improve_v2.py"))
        V2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V2)
        P, _ = V2.add_features(P)
        cols = cfg["features"]; c = cfg["classifier_config"]
        model = V2.rf_clf(M.SEED, c.get("leaf", 10), c.get("mf", 0.33)) if c["type"] in ("rf", "candidate") else \
            V2.lgb_clf(cols, M.SEED, mono=c["monotone"], params=c["params"])
        print(f"using round-2 model: {cfg['classifier']} on {len(cols)} features")
    else:
        cols = columns(P)
        params = json.loads(pd.read_csv(OUT / "table_improved.csv").set_index("Model").params.filter(like="calibrated").iloc[0])
        model = clone(B5.rf(False)).set_params(**{f"randomforestclassifier__{k}": v for k, v in params.items()})
    lab = P.failure.notna()
    last = int(P.loc[lab, "year"].max())
    P["p_failure"], P["model"] = np.nan, ""
    for t in list(range(2005, last + 1)) + [None]:
        tr = P[lab & ((P.year < t) if t else True)]
        te = P[P.year == t] if t else P[P.year > last]
        m = clone(model).fit(tr[cols], tr.failure.astype(int))
        P.loc[te.index, "p_failure"] = m.predict_proba(te[cols])[:, 1]
        P.loc[te.index, "model"] = f"trained {int(tr.year.min())}-{int(tr.year.max())}"
        print(f"year {t or f'{last + 1}-{int(P.year.max())}'}: trained on {len(tr)} district-seasons", flush=True)
    P["risk"] = np.where(P.p_failure >= EX.RED, "Red", np.where(P.p_failure >= EX.AMBER, "Amber", "Green"))

    def score(s):
        s = s[s.failure.notna() & s.p_failure.notna()]; y = s.failure.astype(int)
        return {"district_seasons": len(s), "ROC-AUC": roc_auc_score(y, s.p_failure), "PR-AUC": average_precision_score(y, s.p_failure),
                "base_rate": y.mean(), "red_failure_rate": y[s.risk == "Red"].mean(), "amber_failure_rate": y[s.risk == "Amber"].mean(),
                "green_failure_rate": y[s.risk == "Green"].mean(), "red_amber_recall": y[s.risk != "Green"].sum() / y.sum(),
                "flagged_share": (s.risk != "Green").mean()}
    chk = score(P[P.year.between(2005, 2015)]); rec = score(P[P.year.between(2016, last)])
    print("2005-2015 check:", {k: round(v, 3) for k, v in chk.items()})
    print(f"2016-{last} (DES yields):", {k: round(v, 3) for k, v in rec.items()})
    pd.DataFrame({"2005-2015": chk, f"2016-{last}": rec}).round(3).to_csv(OUT / "table_improved_recent.csv")
    s = P[P.year.between(2016, last) & P.failure.notna()]
    by = s.groupby("year").apply(lambda g: pd.Series({
        "actual_failure_rate": g.failure.mean(), "flagged_red_or_amber": (g.risk != "Green").mean(),
        "recall_red_or_amber": g.failure[g.risk != "Green"].sum() / max(1, g.failure.sum()),
        "red_failure_rate": g.failure[g.risk == "Red"].mean(), "green_failure_rate": g.failure[g.risk == "Green"].mean(),
        "n": len(g)}), include_groups=False)
    by.round(3).to_csv(OUT / "table_improved_recent_by_year.csv"); print(by.round(3).to_string())

    F = P[P.year >= 2016].copy()
    F["factors"] = [factors(r) for r in F.itertuples()]
    season = F[["pre_rain", "early_rain", "mid_rain", "late_rain"]].sum(axis=1)
    hist = W[W.year.between(1990, 2015)]
    normal = hist[["pre_rain", "early_rain", "mid_rain", "late_rain"]].sum(axis=1).groupby(hist.dist_code).mean()
    F["rain_departure"] = 100 * (season / F.dist_code.map(normal) - 1)
    keep = ["year", "dist_code", "state", "district", "risk", "p_failure", "factors", "mid_heat_days", "mid_dry_spell",
            "cum_mid_spei", "anomaly_pct", "failure", "model"]
    F.rename(columns={})[keep].rename(columns={"anomaly_pct": "actual_anomaly_pct", "failure": "actual_failure"}).round(3) \
        .to_csv(OUT / "forecast_improved_2016_2026.csv", index=False)
    fy = F.groupby("year").agg(red=("risk", lambda x: (x == "Red").mean()), amber=("risk", lambda x: (x == "Amber").mean()),
                               mean_p_failure=("p_failure", "mean"), median_rain_departure_pct=("rain_departure", "median"))
    fy.round(3).to_csv(OUT / "table_improved_forecast_by_year.csv"); print(fy.round(3).to_string())

    # drivers: TreeSHAP of a gradient-boosted model on the same features (explanation only)
    tr = P[lab]
    xm = xgb.XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                           min_child_weight=5, random_state=M.SEED, n_jobs=-1, eval_metric="logloss").fit(tr[cols], tr.failure.astype(int))
    sh = xm.get_booster().predict(xgb.DMatrix(tr[cols]), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(sh).mean(axis=0), index=cols)
    imp = imp[~imp.index.str.startswith("zone_")].sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(OUT / "shap_improved.csv"); print(imp.head(10).round(3).to_string())


if __name__ == "__main__":
    main()
