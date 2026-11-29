"""Step 5f: write outputs/IMPROVEMENT_NOTES.md from the round-2 result files (05c, 05d, 05e)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"


def main():
    v2 = json.load(open(OUT / "final_model_v2.json")); dg = json.load(open(OUT / "diag_summary.json"))
    ab = pd.read_csv(OUT / "table_ablation_v2.csv")
    ys = pd.read_csv(OUT / "table_diag_by_year.csv", index_col=0); st = pd.read_csv(OUT / "table_diag_by_state.csv", index_col=0)
    ci, t, tb = v2["bootstrap_95ci"], v2["test"], v2["test_baseline"]
    sd, bsd = v2.get("test_seed_mean_sd", {}), v2.get("baseline_seed_mean_sd", {})
    rt, rb, rec = v2["regressor_test"], v2["regressor_baseline_test"], v2.get("recent_2016_2022", {})
    rsd, rbsd = v2.get("reg_seed_mean_sd", {}), v2.get("reg_baseline_seed_mean_sd", {})
    ci_s = lambda k: f"{ci[k]['difference'][0]:+.3f} to {ci[k]['difference'][1]:+.3f} ({'significant' if ci[k]['significant'] else 'not significant'})"
    worst_states = st.sort_values("rmse", ascending=False).head(3)
    over = ys[(ys.mean_p - ys.failure_rate) > 0.07]
    clf = ab[(ab.task == "classification")]
    kept = clf[clf.step == "1 features"]
    reg = ab[(ab.task == "regression") & ab.step.isin(["0 baseline", "1 features", "2 models", "3 tuning"])]
    L = []
    L += ["# Improvement round 2: notes", "",
          "All numbers come from `outputs/table_ablation_v2.csv` and `outputs/final_model_v2.json` (scripts `src/05c`–`05f`).", "",
          "## Rules followed", "",
          "- Every feature uses same-season weather (known on 15 September) or yields from strictly earlier years. Weather standardisation and SPEI use 1990–2004 only; zones never use yield.",
          "- **Keep/drop decisions and all tuning used an inner forward-chaining validation on 2000–2004** (each year trained on earlier years). "
          "The 2005–2015 forward-chaining test is reported for every step but was never used to choose anything; choosing features by their test score would be tuning on the test years.",
          "- Calibration was fitted only on 2000–2004 out-of-fold predictions; the choice (none / Platt / isotonic) used leave-one-year-out Brier on those years.",
          "- 2016–2022 (DES APY yields) is an untouched final holdout.",
          "- No random K-fold split anywhere.", "",
          "## 1. Diagnosis (before any change)", "",
          f"- A shared state-and-year shock explains **{dg['anomaly_variance_explained_by_state_year_mean']:.0%}** of the variance of the yield anomaly; the year alone explains only {dg['anomaly_variance_explained_by_year_mean']:.0%}. Losses come in state-wide waves, so same-season neighbour/state context should help.",
          f"- Regression error is concentrated in {', '.join(f'{s} (RMSE {r:.0f})' for s, r in worst_states.rmse.items())}. The anomaly is right-skewed (skew {dg['anomaly_skew']}); "
          f"{dg['share_anomaly_below_minus50']:.1%} of district-seasons lose more than half their normal yield.",
          f"- Big positive misses in rebound years (2011 mean residual {ys.loc[2011, 'mean_residual']:+.0f}, 2012 {ys.loc[2012, 'mean_residual']:+.0f} percentage points) after the 2009–2010 droughts.",
          f"- Probabilities are too high in good years: {', '.join(str(int(y)) for y in over.index)} had mean predicted risk well above the actual failure rate.",
          f"- Before round 2: classifier ROC-AUC {dg['overall']['roc_auc']}, PR-AUC {dg['overall']['pr_auc']}; regressor RMSE {dg['overall']['rmse']}, R² {dg['overall']['r2']} (2005–2015).", "",
          "## 2. Features (kept if 2000–2004 validation PR-AUC rose by more than 0.002)", "",
          "| Group | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Kept |", "|---|---|---|---|---|"]
    base = clf[clf.step == "0 baseline"].iloc[0]
    L.append(f"| Baseline (round-1 features) | {f(base['val_PR-AUC'])} | {f(base['test_PR-AUC'])} | {f(base['test_ROC-AUC'])} | – |")
    for _, r in kept.iterrows():
        L.append(f"| {r.variant.lstrip('+ ')} | {f(r['val_PR-AUC'])} | {f(r['test_PR-AUC'])} | {f(r['test_ROC-AUC'])} | {'yes' if str(r.get('kept')) == 'True' else 'no'} |")
    L += ["", "Not tried: monsoon onset/withdrawal dates. They need daily series for 2016–2026 that the live pipeline does not store; June rainfall, June dry spell and the standardised June water balance already capture a late onset.", "",
          "## 3. Models (same features, chosen on validation)", "", "| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC |", "|---|---|---|---|"]
    for _, r in clf[clf.step.isin(["2 models", "3 tuning"])].iterrows():
        L.append(f"| {r.variant} | {f(r['val_PR-AUC'])} | {f(r['test_PR-AUC'])} | {f(r['test_ROC-AUC'])} |")
    L += ["", "- Class re-weighting, balanced bagging, focal loss and monotone constraints did **not** help ranking; LightGBM stayed below the random forest on this small, noisy table. CatBoost could not be installed (no build for Python 3.15).",
          f"- Calibration: {v2['calibration']} (the forest trained without re-weighting is already calibrated; Platt and isotonic made the leave-one-year-out Brier worse).", "",
          "## 4. Regression", "", "| Model | Val RMSE | Test RMSE | Test R² (anomaly) | Test yield-level R² |", "|---|---|---|---|---|"]
    for _, r in reg.iterrows():
        L.append(f"| {r.variant} | {f(r['val_RMSE'], 2)} | {f(r['test_RMSE'], 2)} | {f(r['test_R2'])} | {f(r.get('test_R2_yield_level'))} |")
    L += ["", "**Why anomaly R² is the honest number.** Yield-level R² rebuilds the yield as reference × (1 + predicted anomaly). Most of the variation in yield *level* is between districts (Punjab vs Odisha), which the PMFBY reference already knows from past yields. "
          "That makes yield-level R² look high (about 0.8) even for a model that adds nothing. The anomaly R² measures only what this season's weather and history add, which is what the project claims.", "",
          "## 5. Final result (2005–2015 test, mean of 5 seeds, paired bootstrap over district-years)", "",
          "| Metric | Round 1 | Round 2 | 95% CI of change |", "|---|---|---|---|",
          f"| PR-AUC | {f(bsd.get('PR-AUC', [tb['PR-AUC']])[0])} ± {f(bsd.get('PR-AUC', [0, 0])[1])} | {f(sd.get('PR-AUC', [t['PR-AUC']])[0])} ± {f(sd.get('PR-AUC', [0, 0])[1])} | {ci_s('PR-AUC')} |",
          f"| ROC-AUC | {f(tb['ROC-AUC'])} | {f(t['ROC-AUC'])} | {ci_s('ROC-AUC')} |",
          f"| Brier | {f(tb['Brier'], 4)} | {f(t['Brier'], 4)} | {ci_s('Brier')} |",
          f"| Recall at Red+Amber (P ≥ 0.20) | {f(tb['Recall@RA'])} | {f(t['Recall@RA'])} | – |",
          f"| Share flagged Red+Amber | {f(tb['Flagged@RA'])} | {f(t['Flagged@RA'])} | – |",
          f"| Regression RMSE (pp) | {f(rb['test_RMSE'], 2)}" + (f" ± {rbsd['RMSE'][1]:.2f}" if rbsd else "") + f" | {f(rt['test_RMSE'], 2)}" + (f" ± {rsd['RMSE'][1]:.2f}" if rsd else "") + f" | {ci_s('RMSE')} |",
          f"| Regression MAE (pp) | {f(rb['test_MAE'], 2)} | {f(rt['test_MAE'], 2)} | – |",
          f"| Regression R² (anomaly) | {f(rb['test_R2'])} | {f(rt['test_R2'])} | {ci_s('R2')} |",
          f"| Yield-level R² | {f(rb['test_R2_yield_level'])} | {f(rt['test_R2_yield_level'])} | – |", ""]
    if rec:
        L += [f"**Untouched 2016–2022 DES holdout:** ROC-AUC {f(rec['baseline']['ROC-AUC'])} → {f(rec['final']['ROC-AUC'])}, PR-AUC {f(rec['baseline']['PR-AUC'])} → {f(rec['final']['PR-AUC'])}"
              + (f" (95% CI of PR-AUC change {rec['ci_PR-AUC_diff'][0]:+.3f} to {rec['ci_PR-AUC_diff'][1]:+.3f})" if "ci_PR-AUC_diff" in rec else "")
              + (f"; regression R² {f(rec['reg_baseline']['R2'])} → {f(rec['reg_final']['R2'])}." if "reg_final" in rec else "."), ""]
    L += ["## Honest summary", "",
          "- The gains are **real but small**. The weather-plus-history signal for district failure is close to what this data can give; most remaining error is state-wide shocks and data noise (pests, floods after 15 September, reporting).",
          "- Changes that did not help were dropped: class weighting, balanced bagging, focal loss, monotone LightGBM, stacking.",
          f"- Final classifier: **{v2['classifier']}** on {len(v2['features'])} features. Final regressor: **{v2['regressor']}**.",
          "- Feature selection used a single seed (one full selection run takes about an hour); the final comparison uses 5 seeds.", ""]
    (OUT / "IMPROVEMENT_NOTES.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
