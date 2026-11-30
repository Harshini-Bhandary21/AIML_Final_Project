"""Makes every figure used in the report from the files in ../../data. Run from this folder: python make_figures.py
The cross-validation and model-comparison numbers are read from cv_measured.json and models_measured.json, which were
measured on the running application (Split & CV page and the preset models)."""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score
from sklearn.calibration import calibration_curve
import joblib
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = HERE.parent / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
G, R, B, O = "#2a9d8f", "#d62839", "#1d4e89", "#f4a259"
P = pd.read_parquet(DATA / "panel.parquet"); L = P[P.failure.notna()]
pr = pd.read_parquet(DATA / "predictions_holdout.parquet")
meta = json.load(open(DATA / "champion.json"))
dev, hold = pr[pr.year <= 2015], pr[pr.year >= 2016]

# 1  classes + yield change
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
n = L.failure.value_counts().sort_index()
ax[0].bar(["Normal", "Failure"], n.values, color=[G, R])
for i, v in enumerate(n.values): ax[0].text(i, v + 120, f"{v:,}\n({v/len(L)*100:.1f}%)", ha="center", fontsize=8)
ax[0].set_ylim(0, n.max() * 1.2); ax[0].set_ylabel("District-seasons"); ax[0].set_title("(a) Classes")
ax[1].hist(L.anomaly_pct.clip(-100, 100), bins=50, color=B, edgecolor="white")
ax[1].axvline(-20, color=R, ls="--"); ax[1].set_xlabel("Yield compared with reference (%)"); ax[1].set_ylabel("Count"); ax[1].set_title("(b) Yield change (red line = -20%)")
plt.tight_layout(); plt.savefig(OUT / "eda_target.png", dpi=220); plt.close()

# 2  failures by year and by state, side by side
g = L.groupby("year").failure.mean()
s = L.groupby("state").failure.agg(["mean", "count"]); s = s[s["count"] >= 100].sort_values("mean")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
ax[0].bar(g.index, g.values * 100, color=[R if v > .25 else B for v in g.values]); ax[0].set_xlabel("Year"); ax[0].set_ylabel("Districts that failed (%)"); ax[0].set_title("(a) By year")
ax[1].barh(s.index, s["mean"] * 100, color=[R if v > .15 else B for v in s["mean"]]); ax[1].set_xlabel("Seasons that failed (%)"); ax[1].tick_params(axis="y", labelsize=7); ax[1].set_title("(b) By state")
plt.tight_layout(); plt.savefig(OUT / "fail_year_state.png", dpi=220); plt.close()

# 3  single-input correlations
cols = ["mid_rain", "early_rain", "pre_rain", "mid_dry_spell", "mid_heat_days", "mid_tmax", "mid_rainy_days", "cum_mid_spei", "mid_spei", "irrig_lag", "hist_fail", "lag_anom"]
r = L[cols + ["anomaly_pct"]].corr()["anomaly_pct"].drop("anomaly_pct").sort_values()
fig, ax = plt.subplots(figsize=(5.2, 3)); ax.barh(r.index, r.values, color=[R if v < 0 else G for v in r.values]); ax.axvline(0, color="k", lw=.6)
ax.set_xlabel("Correlation with yield change"); ax.tick_params(axis="y", labelsize=8); plt.tight_layout(); plt.savefig(OUT / "corr.png", dpi=220); plt.close()

# 4  ROC and PR (not used in the report to save pages; handy for the presentation slides)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for d, nm, c in ((dev, "2005-2015", B), (hold, "2016-2022 (unseen)", R)):
    f, t, _ = roc_curve(d.failure, d.p); ax[0].plot(f, t, c=c, label=f"{nm}  AUC {roc_auc_score(d.failure, d.p):.2f}")
    p, rc, _ = precision_recall_curve(d.failure, d.p); ax[1].plot(rc, p, c=c, label=nm); ax[1].axhline(d.failure.mean(), c=c, ls=":", lw=1)
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set_xlabel("False alarm rate"); ax[0].set_ylabel("Failures caught"); ax[0].legend(frameon=False, fontsize=7, loc="lower right"); ax[0].set_title("(a) ROC")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) Precision-recall (dotted = chance)")
plt.tight_layout(); plt.savefig(OUT / "roc_pr.png", dpi=220); plt.close()

# 5  threshold trade-off and calibration, side by side
ts = np.linspace(.05, .7, 27); rows = []
for t in ts:
    f = hold.p >= t; tp = (f & (hold.failure == 1)).sum()
    rows.append((t, tp / (hold.failure == 1).sum(), tp / max(f.sum(), 1), f.mean()))
rows = np.array(rows)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
ax[0].plot(rows[:, 0], rows[:, 1], c=R, label="Failures caught"); ax[0].plot(rows[:, 0], rows[:, 2], c=B, label="Alerts that were right"); ax[0].plot(rows[:, 0], rows[:, 3], c=O, label="Districts flagged")
ax[0].axvline(.2, c="k", ls=":", lw=1); ax[0].axvline(.4, c="k", ls=":", lw=1); ax[0].set_xlabel("Alert threshold"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a) Trade-off on 2016-2022")
for d, nm, c in ((dev, "2005-2015", B), (hold, "2016-2022", R)):
    t, p = calibration_curve(d.failure, d.p, n_bins=8, strategy="quantile"); ax[1].plot(p, t, "o-", c=c, label=nm)
ax[1].plot([0, .6], [0, .6], "k:"); ax[1].set_xlabel("Predicted chance"); ax[1].set_ylabel("Share that really failed"); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) Calibration")
plt.tight_layout(); plt.savefig(OUT / "thr_cal.png", dpi=220); plt.close()

# 6  importance of the final forest
rf = joblib.load(DATA / "champion.joblib")["clf"][-1]
imp = pd.Series(rf.feature_importances_, index=meta["features"]).sort_values().tail(12)
fig, ax = plt.subplots(figsize=(5.2, 3)); ax.barh(imp.index, imp.values, color=B); ax.set_xlabel("Importance in the Random Forest"); ax.tick_params(axis="y", labelsize=8)
plt.tight_layout(); plt.savefig(OUT / "importance.png", dpi=220); plt.close()

# 7  split strategies and model ladder, side by side (measured)
m = json.load(open(HERE / "cv_measured.json"))
names = {"holdout_random": "Random hold-out", "kfold": "K-Fold", "stratified": "Stratified K-Fold", "group_district": "Group by district", "group_year": "Group by year", "forward": "Forward in time"}
cv = {names[k]: v["mean"] for k, v in m.items()}
mm = json.load(open(HERE / "models_measured.json"))["clf"]
lad = {k.replace("Neural Network (MLP)", "MLP").replace("k-Nearest Neighbours", "KNN").replace("Gaussian Naive Bayes", "Naive Bayes").replace("Logistic Regression", "Logistic Reg.").replace("Gradient Boosting", "Grad. Boosting"): v["pr"]
       for k, v in sorted(mm.items(), key=lambda kv: -kv[1]["pr"])}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax[0].bar(cv.keys(), cv.values(), color=[B, B, B, B, R, R]); ax[0].set_ylabel("PR-AUC (Random Forest)"); ax[0].set_title("(a) Six ways to split"); ax[0].tick_params(axis="x", labelsize=7, rotation=40)
for lab in ax[0].get_xticklabels(): lab.set_ha("right")
for i, v in enumerate(cv.values()): ax[0].text(i, v + .01, f"{v:.2f}", ha="center", fontsize=7)
ax[1].bar(lad.keys(), lad.values(), color=B); ax[1].axhline(.097, c=R, ls="--", lw=1); ax[1].text(len(lad) - .6, .105, "chance", color=R, ha="right", fontsize=7)
ax[1].set_ylabel("PR-AUC, years 2016-2022"); ax[1].set_title("(b) Seven classifiers"); ax[1].tick_params(axis="x", labelsize=7, rotation=40)
for lab in ax[1].get_xticklabels(): lab.set_ha("right")
plt.tight_layout(); plt.savefig(OUT / "cv_ladder.png", dpi=220); plt.close()
print("figures written to", OUT)
