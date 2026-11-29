"""Step 6: explanations and advisory.

* SHAP values from the tuned XGBoost failure classifier (XGBoost's exact TreeSHAP via pred_contribs).
* Pruned decision tree (depth 3) -> readable IF-THEN rules.
* Apriori association rules (Unit 6) on discretised stress flags -> rules with consequent FAILURE.
* Rule-based advisory (Unit 1): Green / Amber / Red from forward-chained mid-season probabilities, with top SHAP reasons.
All rules / explanations are learned on years <= 2014 and checked on 2015 (or on the forward-chained test years).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.metrics import precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier, export_text

import importlib.util
spec = importlib.util.spec_from_file_location("m", Path(__file__).with_name("05_models.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"
AMBER, RED = 0.20, 0.40   # advisory cut-offs on calibrated failure probability (fixed a priori)

LABEL = {"pre": "June", "early": "July", "mid": "Aug–mid Sep", "late": "mid Sep–Oct"}
NICE = {"rain": "rainfall", "rainy_days": "rainy days", "heavy_rain_days": "heavy-rain days", "dry_spell": "longest dry spell",
        "tmax": "mean Tmax", "tmin": "mean Tmin", "heat_days": "heat days (Tmax≥35°C)", "warm_nights": "warm nights (Tmin≥25°C)",
        "gdd": "growing degree days", "spei": "SPEI"}


def nice(c):
    if c == "lag_anom": return "last year's yield anomaly"
    if c == "irrig_lag": return "irrigated share"
    if c.startswith("zone_"): return f"zone {c[5:]}"
    if c == "cum_mid_spei": return "SPEI Jun–mid Sep (cumulative)"
    if c == "season_spei": return "SPEI Jun–Oct (season)"
    st, var = c.split("_", 1)
    return f"{NICE.get(var, var)}, {LABEL.get(st, st)}"


def main():
    d = M.load(); fs = M.feature_sets(d.columns)
    hp = json.load(open(OUT / "chosen_hyperparameters.json"))
    pos_w = float((d[d.year <= 2004].failure == 0).sum() / (d[d.year <= 2004].failure == 1).sum())
    tr, te = d[d.year <= 2014], d[d.year == 2015]

    # ---------- SHAP on mid-season XGBoost (the early-warning model) ----------
    cols = fs["MID"]
    p = {k: v for k, v in hp["clf|MID|XGBoost"].items() if k != "threshold"}
    model = M.clf_models(pos_w)["XGBoost"][0].set_params(**p).fit(tr[cols], tr.failure)
    booster = model.get_booster()
    sh_tr = booster.predict(xgb.DMatrix(tr[cols]), pred_contribs=True)[:, :-1]
    sh_te = booster.predict(xgb.DMatrix(te[cols]), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(sh_tr).mean(0), index=cols).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(OUT / "shap_importance.csv")
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=160)
    ax.barh([nice(c) for c in top.index], top.values, color="#2f6b3a")
    ax.set_xlabel("mean |SHAP| (log-odds of failure)"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Drivers of the mid-season failure warning (XGBoost)", fontsize=9)
    ax.tick_params(labelsize=7.5); fig.tight_layout(); fig.savefig(OUT / "fig_shap_importance.png"); plt.close(fig)

    # dependence plot for the top two climate drivers
    clim = [c for c in imp.index if c not in ("lag_anom", "irrig_lag") and not c.startswith("zone_")][:2]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), dpi=160)
    for ax, c in zip(axs, clim):
        j = cols.index(c)
        ax.scatter(tr[c], sh_tr[:, j], s=3, alpha=.35, color="#2f6b3a", linewidths=0)
        ax.axhline(0, color="#999", lw=.6); ax.set_xlabel(nice(c), fontsize=7.5); ax.set_ylabel("SHAP", fontsize=7.5)
        ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("How the two strongest climate drivers change failure risk", fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "fig_shap_dependence.png"); plt.close(fig)

    # ---------- decision-tree rules ----------
    tcols = [c for c in fs["MID"] if not c.startswith("zone_")]
    trn = tr[tcols].fillna(tr[tcols].median())
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=60, class_weight="balanced", random_state=0).fit(trn, tr.failure)
    rules = export_text(dt, feature_names=[nice(c) for c in tcols], decimals=1, show_weights=False)
    ten = te[tcols].fillna(tr[tcols].median())
    yh = dt.predict(ten)
    (OUT / "decision_tree_rules.txt").write_text(
        rules + f"\nTest 2015: recall {recall_score(te.failure, yh):.2f}, precision {precision_score(te.failure, yh):.2f}\n")

    # ---------- Apriori ----------
    q = lambda c, a: tr[c].quantile(a)
    flags = {
        "mid heat days high": lambda x: x.mid_heat_days >= max(q("mid_heat_days", .75), 1),
        "mid SPEI ≤ −1": lambda x: x.mid_spei <= -1,
        "cum. SPEI to mid-Sep ≤ −1": lambda x: x.cum_mid_spei <= -1,
        "July SPEI ≤ −1": lambda x: x.early_spei <= -1,
        "June SPEI ≤ −1": lambda x: x.pre_spei <= -1,
        "July dry spell long": lambda x: x.early_dry_spell >= q("early_dry_spell", .75),
        "mid dry spell long": lambda x: x.mid_dry_spell >= q("mid_dry_spell", .75),
        "mid rain low": lambda x: x.mid_rain <= q("mid_rain", .25),
        "mid Tmax high": lambda x: x.mid_tmax >= q("mid_tmax", .75),
        "late SPEI ≤ −1": lambda x: x.late_spei <= -1,
        "low irrigation": lambda x: x.irrig_lag <= q("irrig_lag", .25),
        "last year poor (≤ −10%)": lambda x: x.lag_anom <= -10,
    }
    def items(x):
        b = pd.DataFrame({k: f(x).fillna(False).astype(bool) for k, f in flags.items()})
        b["FAILURE"] = x.failure.astype(bool).values; return b
    B = items(tr)
    fi = apriori(B, min_support=0.015, use_colnames=True, max_len=4)
    ar = association_rules(fi, metric="confidence", min_threshold=0.30)
    ar = ar[ar.consequents == frozenset({"FAILURE"})].copy()
    ar["antecedents"] = ar.antecedents.apply(lambda s: " AND ".join(sorted(s)))
    ar = ar.sort_values(["lift", "support"], ascending=False).drop_duplicates("antecedents")
    Bt = items(te)   # check each rule on the unseen 2015 season
    def conf_2015(a):
        m = np.logical_and.reduce([Bt[k] for k in a.split(" AND ")])
        return pd.Series({"n_2015": int(m.sum()), "confidence_2015": Bt.FAILURE[m].mean() if m.sum() else np.nan})
    ar = pd.concat([ar[["antecedents", "support", "confidence", "lift"]].reset_index(drop=True),
                    ar.antecedents.apply(conf_2015).reset_index(drop=True)], axis=1)
    ar.head(15).round(3).to_csv(OUT / "apriori_rules.csv", index=False)

    # ---------- advisory from forward-chained mid-season probabilities ----------
    # Calibrated probability: same tuned XGBoost but WITHOUT class re-weighting, so P matches real frequencies.
    # Cut-offs are fixed by meaning, not tuned on test data: Red = P >= 40%, Amber = P >= 20% (base rate ~15%).
    pred = pd.read_csv(PROC / "predictions.csv")
    cal = M.clf_models(1.0)["XGBoost"][0].set_params(**p)
    pred["p_cal_mid"] = M.outer(cal, d, cols, "failure")
    pred.to_csv(PROC / "predictions.csv", index=False)
    amber, red = AMBER, RED
    t = pred[pred.year.isin(M.TEST_YEARS)].copy()
    t["risk"] = np.where(t.p_cal_mid >= red, "Red", np.where(t.p_cal_mid >= amber, "Amber", "Green"))
    lv = (t.groupby("risk").agg(district_years=("failure", "size"), actual_failures=("failure", "sum"))
          .reindex(["Red", "Amber", "Green"]))
    lv["failure_rate_in_level"] = lv.actual_failures / lv.district_years
    lv["share_of_all_failures"] = lv.actual_failures / t.failure.sum()
    lv.round(3).to_csv(OUT / "table_advisory_levels.csv")
    yr = t.groupby("year").apply(lambda g: pd.Series({
        "actual_failure_rate": g.failure.mean(), "flagged_red_or_amber": (g.risk != "Green").mean(),
        "recall_red_or_amber": ((g.risk != "Green") & (g.failure == 1)).sum() / max(g.failure.sum(), 1)}))
    yr.round(3).to_csv(OUT / "table_by_year.csv")

    # 2015 advisory cards with top-3 SHAP reasons (pushing risk up)
    t15 = t[t.year == 2015].reset_index(drop=True)
    te_idx = {(r.dist_code): i for i, r in enumerate(te.itertuples())}
    cards = []
    for r in t15.itertuples():
        i = te_idx.get(r.dist_code)
        s = pd.Series(sh_te[i], index=cols)
        s = s[[c for c in cols if not c.startswith("zone_")]].sort_values(ascending=False)
        reasons = "; ".join(f"{nice(c)} = {te.iloc[i][c]:.1f}" for c in s.index[:3] if s[c] > 0)
        cards.append({"state": r.state, "district": r.district, "risk": r.risk, "p_failure": round(r.p_cal_mid, 3),
                      "actual_anomaly_pct": round(r.anomaly_pct, 1), "actual_failure": int(r.failure), "top_reasons": reasons})
    pd.DataFrame(cards).sort_values("p_failure", ascending=False).to_csv(OUT / "advisory_2015.csv", index=False)
    json.dump({"amber": amber, "red": red}, open(OUT / "advisory_thresholds.json", "w"))
    print(imp.head(10).round(3).to_string()); print(rules); print(ar.head(8).round(3).to_string()); print(lv.round(3)); print(yr.round(3))


if __name__ == "__main__":
    main()
