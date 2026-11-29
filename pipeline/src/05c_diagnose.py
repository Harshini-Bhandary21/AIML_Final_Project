"""Step 5c: diagnose where the current models' errors come from (no model changes).

Uses the step-5b feature set and the same forward-chaining test (2005-2015, each year trained on earlier years only).
Classifier: calibrated random forest (step 5b settings). Regressor: random forest on the yield anomaly.
Outputs: outputs/table_diag_by_{year,state,zone,irrigation}.csv, outputs/fig_diag_residuals.png,
         outputs/diag_summary.json (variance shares: how much of the anomaly is a common state-year shock).
"""
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


M, B5 = mod("05_models"), mod("05b_improved_model")


def main():
    d, A, B, C = B5.build()
    cols = M.feature_sets(d.columns)["MID"] + A + B + C
    params = json.loads(pd.read_csv(OUT / "table_improved.csv").set_index("Model").params.filter(like="calibrated").iloc[0])
    clf = clone(B5.rf(False)).set_params(**{f"randomforestclassifier__{k}": v for k, v in params.items()})
    reg = make_pipeline(SimpleImputer(strategy="median"),
                        RandomForestRegressor(n_estimators=500, min_samples_leaf=10, max_features=0.33, random_state=M.SEED, n_jobs=-1))
    d["p"] = M.outer(clf, d, cols, "failure")
    d["yhat"] = M.outer(reg, d, cols, "anomaly_pct")
    t = d[d.year.isin(M.TEST_YEARS)].copy()
    t["res"] = t.anomaly_pct - t.yhat
    t["brier"] = (t.p - t.failure) ** 2
    t["irr_q"] = pd.qcut(t.irrig_lag, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])

    def summ(g):
        y = g.failure
        return pd.Series({"n": len(g), "failure_rate": y.mean(), "mean_p": g.p.mean(), "brier": g.brier.mean(),
                          "roc_auc": roc_auc_score(y, g.p) if y.nunique() == 2 else np.nan,
                          "pr_auc": average_precision_score(y, g.p) if y.nunique() == 2 else np.nan,
                          "anomaly_sd": g.anomaly_pct.std(), "rmse": np.sqrt((g.res ** 2).mean()), "mean_residual": g.res.mean()})
    tabs = {}
    for key, col in [("year", "year"), ("state", "state"), ("zone", "zone"), ("irrigation", "irr_q")]:
        tb = t.groupby(col, observed=True).apply(summ, include_groups=False).round(3)
        tb.to_csv(OUT / f"table_diag_by_{key}.csv"); tabs[key] = tb

    # how much of the anomaly is a shared state-year shock? (descriptive, test years only)
    sy = t.groupby(["state", "year"]).anomaly_pct.transform("mean")
    share_sy = 1 - ((t.anomaly_pct - sy) ** 2).sum() / ((t.anomaly_pct - t.anomaly_pct.mean()) ** 2).sum()
    yr = t.groupby("year").anomaly_pct.transform("mean")
    share_y = 1 - ((t.anomaly_pct - yr) ** 2).sum() / ((t.anomaly_pct - t.anomaly_pct.mean()) ** 2).sum()
    tail = float((t.anomaly_pct < -50).mean())
    summary = {"test_rows": len(t), "anomaly_variance_explained_by_year_mean": round(share_y, 3),
               "anomaly_variance_explained_by_state_year_mean": round(share_sy, 3),
               "share_anomaly_below_minus50": round(tail, 3), "anomaly_skew": round(float(t.anomaly_pct.skew()), 2),
               "overall": {"roc_auc": round(roc_auc_score(t.failure, t.p), 3), "pr_auc": round(average_precision_score(t.failure, t.p), 3),
                           "rmse": round(float(np.sqrt((t.res ** 2).mean())), 2),
                           "r2": round(float(1 - (t.res ** 2).sum() / ((t.anomaly_pct - t.anomaly_pct.mean()) ** 2).sum()), 3)}}
    json.dump(summary, open(OUT / "diag_summary.json", "w"), indent=1)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8), dpi=130)
    ty = tabs["year"]
    ax[0, 0].bar(ty.index - 0.2, ty.failure_rate, 0.4, label="actual failure rate", color="#a9b4c3")
    ax[0, 0].bar(ty.index + 0.2, ty.mean_p, 0.4, label="mean predicted P", color="#1f4e8c")
    ax[0, 0].set_title("By year: failure rate vs mean predicted probability"); ax[0, 0].legend(fontsize=8)
    ts = tabs["state"].sort_values("rmse")
    ax[0, 1].barh(ts.index, ts.rmse, color="#1f4e8c"); ax[0, 1].set_title("By state: anomaly RMSE (% points)"); ax[0, 1].tick_params(labelsize=7)
    ti = tabs["irrigation"]
    ax[1, 0].bar(ti.index.astype(str), ti.rmse, color="#d99a1e"); ax[1, 0].set_title("By irrigation quintile: anomaly RMSE")
    ax2 = ax[1, 0].twinx(); ax2.plot(ti.index.astype(str), ti.failure_rate, "o-", color="#c0392b"); ax2.set_ylabel("failure rate", color="#c0392b")
    ax[1, 1].scatter(t.yhat, t.anomaly_pct, s=3, alpha=.3, color="#1f4e8c"); ax[1, 1].axhline(-20, color="#c0392b", ls="--", lw=1)
    ax[1, 1].set_xlabel("predicted anomaly (%)"); ax[1, 1].set_ylabel("actual anomaly (%)"); ax[1, 1].set_title("Regression: predicted vs actual")
    fig.tight_layout(); fig.savefig(OUT / "fig_diag_residuals.png"); plt.close(fig)
    print(json.dumps(summary, indent=1))
    for k, tb in tabs.items():
        print(f"\n--- by {k} ---"); print(tb[["n", "failure_rate", "mean_p", "roc_auc", "pr_auc", "brier", "rmse", "mean_residual"]].to_string())


if __name__ == "__main__":
    main()
