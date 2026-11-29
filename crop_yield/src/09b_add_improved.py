"""Step 9b: add the improved model (steps 5b and 8b) to website/data.js under the key "improved".

Only adds/replaces DATA.improved; every other key written by step 9 is left unchanged.
"""
import json
import re
from pathlib import Path

import importlib.util

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, WEB = ROOT / "outputs", ROOT / "website"
NICE = {
    "st_z_mid_rain": "State rainfall anomaly, Aug–mid Sep", "hist_sd": "District's past yield volatility",
    "lag_yield_rel": "Last year's yield vs normal", "hist_fail": "District's past failure rate",
    "lag_anom": "Last year's yield anomaly", "st_cum_mid_spei": "State drought, Jun–mid Sep (SPEI)",
    "st_mid_spei": "State drought at flowering (SPEI)", "st_lag_anom": "State's yield anomaly last year",
    "st_z_early_rain": "State rainfall anomaly, July", "st_z_cum_mid_wbal": "State water-balance anomaly",
    "z_cum_mid_wbal": "Water-balance anomaly, Jun–mid Sep", "st_dry_mid_spei": "Share of state in drought at flowering",
    "irrig_lag": "Irrigated share", "cum_mid_spei": "Drought, Jun–mid Sep (SPEI)",
}


NEW = {"hist_sd": "Past yield volatility", "hist_fail": "Past failure rate", "irrig_lag": "Irrigated share",
       "lag_yield_rel": "Last year's yield vs normal", "lag_anom": "Last year's yield anomaly", "lag2_anom": "Yield anomaly 2 years ago",
       "st_cum_mid_spei": "State drought, Jun–mid Sep", "st_mid_spei": "State drought at flowering",
       "st_dry_cum_mid_spei": "Share of state in drought", "st_dry_mid_spei": "Share of state in drought at flowering",
       "st_lag_anom": "State yield anomaly last year", "ref_growth": "Yield trend (5 years)", "log_area": "Rice area",
       "lag3_anom": "Yield anomaly 3 years ago", "mean_anom_3y": "Average yield anomaly, last 3 years", "fail_last5": "Failures in the last 5 years",
       "te_state_fail": "State's past failure rate", "te_state_anom": "State's past average anomaly", "te_dist_anom": "District's past average anomaly",
       "ix_spei_gap": "Drought × unirrigated share", "ix_dry_gap": "Dry spell × unirrigated share", "ix_heat_gap": "Heat × unirrigated share",
       "ix_deficit_heat": "Rain deficit × heat at flowering", "ix_state_gap": "State drought × unirrigated share",
       "zs_wb_2m": "Water balance Jul–mid Sep (standardised)", "zs_wb_15m": "Water balance at flowering (standardised)",
       "zs_pre_wbal": "June water balance (standardised)", "nb_cum_mid_spei": "Neighbours' drought, Jun–mid Sep",
       "nb_mid_spei": "Neighbours' drought at flowering", "nb_z_mid_rain": "Neighbours' rainfall anomaly",
       "nb_z_cum_mid_wbal": "Neighbours' water-balance anomaly", "nb_z_mid_heat_days": "Neighbours' heat anomaly",
       "nb_z_mid_dry_spell": "Neighbours' dry-spell anomaly"}


ZN = {"pre_rain": "June rainfall", "early_rain": "July rainfall", "mid_rain": "Rainfall at flowering",
      "early_dry_spell": "July dry spell", "mid_dry_spell": "Dry spell at flowering", "early_heat_days": "July heat days",
      "mid_heat_days": "Heat days at flowering", "mid_tmax": "Day temperature at flowering",
      "mid_rainy_days": "Rainy days at flowering", "cum_mid_wbal": "Water balance Jun–mid Sep"}


def nice(c):
    if c in NEW: return NEW[c]
    if c.startswith("st_z_"): return "State " + ZN.get(c[5:], c[5:]).lower() + " anomaly"
    if c.startswith("z_"): return ZN.get(c[2:], c[2:]) + " anomaly"
    spec = importlib.util.spec_from_file_location("ex", Path(__file__).with_name("06_explain.py"))
    ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
    return ex.nice(c)


def main():
    path = WEB / "data.js"
    txt = path.read_text()
    data = json.loads(re.match(r"window\.DATA = (.*);\s*$", txt, re.S).group(1))
    rd = lambda df: json.loads(df.round(4).to_json(orient="records"))
    imp = pd.read_csv(OUT / "importance_improved.csv", index_col=0).importance.head(10)
    data["improved"] = {
        "table": rd(pd.read_csv(OUT / "table_improved.csv")),
        "levels": rd(pd.read_csv(OUT / "table_advisory_levels_improved.csv")),
        "by_year": rd(pd.read_csv(OUT / "table_by_year_improved.csv")),
        "adv2015": rd(pd.read_csv(OUT / "advisory_2015_improved.csv")),
        "importance": [{"driver": NICE.get(k, k), "v": round(float(v), 4)} for k, v in imp.items()],
    }
    v2 = OUT / "final_model_v2.json"
    if v2.exists():   # round-2 model (steps 5d/5e) replaces the round-1 headline numbers; round-1 rows are kept for comparison
        cfg = json.load(open(v2)); t = cfg["test"]
        f1 = 2 * t["Precision@RA"] * t["Recall@RA"] / max(1e-9, t["Precision@RA"] + t["Recall@RA"])
        old = [dict(r, Model="Round 1: " + r["Model"].replace("Same, calibrated (no re-weighting) - used for advisory", "random forest, calibrated")
                         .replace("Random forest + history/anomaly/state features", "random forest, class-weighted")) for r in data["improved"]["table"]]
        new = {"Model": f"Round 2 (final): random forest + {len(cfg['features'])} features, calibrated, mean of 5 seeds", "Features": "Mid-season",
               "ROC-AUC": t["ROC-AUC"], "PR-AUC": t["PR-AUC"], "Recall": t["Recall@RA"], "Precision": t["Precision@RA"], "F1": f1, "Threshold": 0.2}
        data["improved"]["table"] = [new] + old
        data["improved"]["levels"] = rd(pd.read_csv(OUT / "table_advisory_levels_v2.csv"))
        data["improved"]["by_year"] = rd(pd.read_csv(OUT / "table_by_year_v2.csv"))
        a15 = pd.read_csv(OUT / "advisory_2015_v2.csv"); a15["district"] = a15.district.str.split(" / ").str[-1].str.strip()
        data["improved"]["adv2015"] = rd(a15)
        data["improved"]["reg_v2"] = rd(pd.read_csv(OUT / "table_regression_v2.csv"))
        data["improved"]["v2"] = {k: cfg[k] for k in ["classifier", "calibration", "test", "test_baseline", "test_seed_mean_sd", "baseline_seed_mean_sd",
                                                     "regressor", "regressor_test", "regressor_baseline_test", "bootstrap_95ci", "recent_2016_2022"] if k in cfg}
    fc = OUT / "forecast_improved_2016_2026.csv"
    if fc.exists():
        f = pd.read_csv(fc)
        num = lambda v: None if pd.isna(v) else round(float(v), 1)
        data["improved"]["risk_by_year"] = {int(y): {int(r.dist_code): [r.risk, round(float(r.p_failure), 3), num(r.actual_anomaly_pct)]
                                                     for r in g.itertuples()} for y, g in f.groupby("year")}
        last = int(f.year.max())
        data["improved"]["districts2026"] = [{"code": int(r.dist_code), "district": r.district, "state": r.state, "risk": r.risk,
                                              "p": round(float(r.p_failure), 3), "heat": int(r.mid_heat_days), "dry": int(r.mid_dry_spell),
                                              "spei": round(float(r.cum_mid_spei), 2), "reasons": r.factors if isinstance(r.factors, str) else ""}
                                             for r in f[f.year == last].itertuples()]
        data["improved"]["forecast_by_year"] = rd(pd.read_csv(OUT / "table_improved_forecast_by_year.csv"))
        rec = pd.read_csv(OUT / "table_improved_recent.csv", index_col=0)
        data["improved"]["recent"] = {c: {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in rec[c].items()} for c in rec.columns}
        data["improved"]["recent_by_year"] = rd(pd.read_csv(OUT / "table_improved_recent_by_year.csv"))
        sh = pd.read_csv(OUT / "shap_improved.csv", index_col=0).iloc[:, 0].head(10)
        data["improved"]["shap"] = [{"driver": nice(k), "v": round(float(v), 3)} for k, v in sh.items()]
        chk = OUT / "apy_icrisat_check.json"
        if chk.exists(): data["improved"]["apy_check"] = json.load(open(chk))
        data["improved"]["last_yield_year"] = int(f.loc[f.actual_failure.notna(), "year"].max())
    path.write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("added DATA.improved:", {k: (len(v) if hasattr(v, "__len__") else v) for k, v in data["improved"].items()})


if __name__ == "__main__":
    main()
