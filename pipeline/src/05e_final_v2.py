"""Step 5e: final evaluation of the round-2 models chosen in step 5d (5 seeds, bootstrap CIs, 2016-2022 holdout).

Reads outputs/final_model_v2.json (the choices made on the 2000-2004 validation years in step 5d) and re-evaluates:
  * classifier and regressor on the 2005-2015 forward-chaining test, mean +- sd over 5 seeds;
  * paired bootstrap 95% CIs (1000 resamples of district-years) against the step-5b baseline;
  * the 2016-2022 DES APY holdout (each year trained on labelled years < t).
Writes the results back into final_model_v2.json, adds the 5-seed rows to table_ablation_v2.csv and writes the
advisory tables used by the website (table_advisory_levels_v2.csv, table_by_year_v2.csv, advisory_2015_v2.csv,
table_regression_v2.csv).
"""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
spec = importlib.util.spec_from_file_location("v2", Path(__file__).with_name("05d_improve_v2.py"))
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
log = V.log


def make_clf(cfg, feat):
    c = cfg["classifier_config"]
    if c["type"] == "rf": return lambda sd: V.rf_clf(sd, c["leaf"], c["mf"])
    if c["type"] == "lightgbm": return lambda sd: V.lgb_clf(feat, sd, mono=c["monotone"], params=c["params"])
    return lambda sd: V.rf_clf(sd)


def hurdle_chain(P, feat, mk, years, sd):
    lab = P[P.failure.notna()]; out = pd.Series(np.nan, index=P.index)
    for t in years:
        tr, te = lab[lab.year < t], P[P.year == t]
        pc = V.proba(mk(sd).fit(tr[feat], tr.failure.astype(int)), te[feat])
        f, nf = tr[tr.failure == 1], tr[tr.failure == 0]
        a = V.rf_reg(sd).fit(f[feat], f.anomaly_pct).predict(te[feat]); b = V.rf_reg(sd).fit(nf[feat], nf.anomaly_pct).predict(te[feat])
        out[te.index] = pc * a + (1 - pc) * b
    return out


def main():
    cfg = json.load(open(OUT / "final_model_v2.json"))
    P, groups = pd.read_pickle(OUT / "v2_panel.pkl")
    base = V.B8.columns(P); feat = cfg["features"]; mk = make_clf(cfg, feat)
    lab = P.failure.notna(); it = P.index[P.year.isin(V.TEST) & lab]; yt = P.loc[it, "failure"].astype(int)
    yrt, ref_t, ylev_t = P.loc[it, "anomaly_pct"], P.loc[it, "ref_t"], P.loc[it, "yield_kgha"]
    S = V.SEEDS
    # classifier: 5 seeds new vs baseline
    new = [V.chain(P, feat, lambda: mk(sd), V.TEST)[it].values for sd in S]; log("classifier seeds done")
    old = [V.chain(P, base, lambda: V.rf_clf(sd), V.TEST)[it].values for sd in S]; log("baseline seeds done")
    ms = lambda L, fn: [float(fn(yt, x)) for x in L]
    pn, po = np.mean(new, 0), np.mean(old, 0)
    # regression: hurdle (if chosen) vs RF baseline, 5 seeds
    reg_name = cfg["regressor"]
    if reg_name.startswith("Hurdle"): rn = [hurdle_chain(P, feat, mk, V.TEST, sd)[it].values for sd in S]
    elif "LightGBM tuned" in reg_name:
        obj = cfg["reg_lgb_objective"]; rn = [V.chain(P, feat, lambda: V.lgb_reg(sd, obj, cfg["reg_lgb_params"], alpha=15.0 if obj == "huber" else None), V.TEST, target="anomaly_pct")[it].values for sd in S]
    else: rn = [V.chain(P, feat, lambda: V.rf_reg(sd), V.TEST, target="anomaly_pct")[it].values for sd in S]
    log("regression seeds done")
    ro = [V.chain(P, base, lambda: V.rf_reg(sd), V.TEST, target="anomaly_pct")[it].values for sd in S]
    rnm, rom = np.mean(rn, 0), np.mean(ro, 0)
    sd_stats = lambda L, fn, y=yt: [float(np.mean([fn(y, x) for x in L])), float(np.std([fn(y, x) for x in L]))]
    cfg["test_seed_mean_sd"] = {"PR-AUC": sd_stats(new, average_precision_score), "ROC-AUC": sd_stats(new, roc_auc_score),
                                "Brier": sd_stats(new, brier_score_loss)}
    cfg["baseline_seed_mean_sd"] = {"PR-AUC": sd_stats(old, average_precision_score), "ROC-AUC": sd_stats(old, roc_auc_score),
                                    "Brier": sd_stats(old, brier_score_loss)}
    cfg["reg_seed_mean_sd"] = {"RMSE": sd_stats(rn, V.rmse, yrt), "R2": sd_stats(rn, r2_score, yrt)}
    cfg["reg_baseline_seed_mean_sd"] = {"RMSE": sd_stats(ro, V.rmse, yrt), "R2": sd_stats(ro, r2_score, yrt)}
    cfg["test"] = V.clf_metrics(yt, pn); cfg["test_baseline"] = V.clf_metrics(yt, po)
    cfg["regressor_test"] = {**{"test_" + k: v for k, v in V.reg_metrics(yrt, rnm, ref_t, ylev_t).items()}}
    cfg["regressor_baseline_test"] = {**{"test_" + k: v for k, v in V.reg_metrics(yrt, rom, ref_t, ylev_t).items()}}
    cis = {"PR-AUC": V.boot_ci(yt.values, po, pn, average_precision_score), "ROC-AUC": V.boot_ci(yt.values, po, pn, roc_auc_score),
           "Brier": V.boot_ci(yt.values, po, pn, brier_score_loss), "RMSE": V.boot_ci(yrt.values, rom, rnm, V.rmse), "R2": V.boot_ci(yrt.values, rom, rnm, r2_score)}
    cfg["bootstrap_95ci"] = {k: {"baseline": v[0], "new": v[1], "difference": v[2], "significant": bool(v[2][0] > 0 or v[2][1] < 0)} for k, v in cis.items()}
    # 2016-2022 holdout
    ri = P.index[P.year.isin(V.RECENT) & lab]; yr_ = P.loc[ri, "failure"].astype(int); yra = P.loc[ri, "anomaly_pct"]
    pr_new = np.mean([V.chain(P, feat, lambda: mk(sd), V.RECENT)[ri].values for sd in S[:3]], 0)
    pr_old = np.mean([V.chain(P, base, lambda: V.rf_clf(sd), V.RECENT)[ri].values for sd in S[:3]], 0)
    rr_new = hurdle_chain(P, feat, mk, V.RECENT, 42)[ri].values if reg_name.startswith("Hurdle") else V.chain(P, feat, lambda: V.rf_reg(42), V.RECENT, target="anomaly_pct")[ri].values
    rr_old = V.chain(P, base, lambda: V.rf_reg(42), V.RECENT, target="anomaly_pct")[ri].values
    cfg["recent_2016_2022"] = {"final": V.clf_metrics(yr_, pr_new), "baseline": V.clf_metrics(yr_, pr_old),
                               "reg_final": V.reg_metrics(yra, rr_new), "reg_baseline": V.reg_metrics(yra, rr_old),
                               "ci_PR-AUC_diff": V.boot_ci(yr_.values, pr_old, pr_new, average_precision_score)[2],
                               "ci_ROC-AUC_diff": V.boot_ci(yr_.values, pr_old, pr_new, roc_auc_score)[2]}
    json.dump(cfg, open(OUT / "final_model_v2.json", "w"), indent=1, default=float)

    # ablation rows for the 5-seed final evaluation
    ab = pd.read_csv(OUT / "table_ablation_v2.csv")
    ab = ab[ab.step != "5 final (5 seeds)"]
    t, tb = cfg["test"], cfg["test_baseline"]
    extra = [{"task": "classification", "step": "5 final (5 seeds)", "variant": "Baseline: RF, step-5b features", "test_ROC-AUC": tb["ROC-AUC"], "test_PR-AUC": tb["PR-AUC"],
              "test_Brier": tb["Brier"], "test_Recall@RA": tb["Recall@RA"], "test_PR-AUC_sd": cfg["baseline_seed_mean_sd"]["PR-AUC"][1]},
             {"task": "classification", "step": "5 final (5 seeds)", "variant": f"Final: {cfg['classifier']} on {len(feat)} features", "test_ROC-AUC": t["ROC-AUC"], "test_PR-AUC": t["PR-AUC"],
              "test_Brier": t["Brier"], "test_Recall@RA": t["Recall@RA"], "test_PR-AUC_sd": cfg["test_seed_mean_sd"]["PR-AUC"][1]},
             {"task": "regression", "step": "5 final (5 seeds)", "variant": "Baseline: RF regressor, step-5b features", **cfg["regressor_baseline_test"], "test_RMSE_sd": cfg["reg_baseline_seed_mean_sd"]["RMSE"][1]},
             {"task": "regression", "step": "5 final (5 seeds)", "variant": f"Final: {reg_name}", **cfg["regressor_test"], "test_RMSE_sd": cfg["reg_seed_mean_sd"]["RMSE"][1]}]
    pd.concat([ab, pd.DataFrame(extra)], ignore_index=True).round(4).to_csv(OUT / "table_ablation_v2.csv", index=False)

    # website / report tables
    tt = P.loc[it, ["dist_code", "year", "state", "district", "failure", "anomaly_pct"]].copy(); tt["p"] = pn
    tt["risk"] = np.where(tt.p >= V.RED, "Red", np.where(tt.p >= V.AMBER, "Amber", "Green"))
    lv = tt.groupby("risk").agg(district_years=("failure", "size"), actual_failures=("failure", "sum"))
    lv["failure_rate_in_level"] = lv.actual_failures / lv.district_years; lv["share_of_all_failures"] = lv.actual_failures / lv.actual_failures.sum()
    lv.reindex(["Red", "Amber", "Green"]).reset_index().round(4).to_csv(OUT / "table_advisory_levels_v2.csv", index=False)
    tt.groupby("year").apply(lambda g: pd.Series({"actual_failure_rate": g.failure.mean(), "flagged_red_or_amber": (g.risk != "Green").mean(),
        "recall_red_or_amber": g.failure[g.risk != "Green"].sum() / max(1, g.failure.sum())}), include_groups=False).round(4).to_csv(OUT / "table_by_year_v2.csv")
    a15 = tt[tt.year == 2015].sort_values("p", ascending=False).head(12).rename(columns={"p": "p_failure", "anomaly_pct": "actual_anomaly_pct", "failure": "actual_failure"})
    a15[["state", "district", "risk", "p_failure", "actual_anomaly_pct", "actual_failure"]].round(3).to_csv(OUT / "advisory_2015_v2.csv", index=False)
    rg = ab[ab.task == "regression"].drop_duplicates("variant", keep="last")
    rg = pd.concat([rg, pd.DataFrame(extra[2:])]).drop_duplicates("variant", keep="last")
    rg[["step", "variant", "test_MAE", "test_RMSE", "test_R2", "test_R2_yield_level"]].round(4).to_csv(OUT / "table_regression_v2.csv", index=False)
    print(json.dumps({k: cfg[k] for k in ["classifier", "test", "test_baseline", "test_seed_mean_sd", "baseline_seed_mean_sd", "regressor",
                                          "regressor_test", "regressor_baseline_test", "reg_seed_mean_sd", "bootstrap_95ci", "recent_2016_2022"]}, indent=1, default=float))
    print(lv.round(3).to_string())


if __name__ == "__main__":
    main()
