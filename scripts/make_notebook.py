"""Build notebooks/Rice_EWS_A_to_I.ipynb (rubric A -> I) from the SAME `ml/` package the web app uses,
so every number in the notebook equals the number on the site.  Execute it afterwards with:

    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/Rice_EWS_A_to_I.ipynb
"""
from pathlib import Path

import nbformat as nbf

APP = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Rice Crop-Failure Early Warning — ML workflow A → I
**Name:** {{NAME}} · **Seat No.:** {{SEAT_NO}} · **PRN:** {{PRN}}
**Course:** Artificial Intelligence & Machine Learning (2304322L), MIT Academy of Engineering
**GitHub:** {{GITHUB_URL}} · **Live app:** {{APP_URL}}

**Problem statement.** Using growth-stage weather stress that is known by mid-September, predict whether a district's kharif rice yield will
fall below **80 % of its reference yield** (the PMFBY crop-insurance indemnity rule), so agriculture departments and insurers can act before harvest.
Output: Red / Amber / Green advice per district.

This notebook imports the same `ml/` package that powers the live web app, so numbers here equal numbers on the site.
""")
code(r"""
# --- Setup: works locally and in Google Colab ---------------------------------------------------------------------
import os, sys, warnings, subprocess
warnings.filterwarnings("ignore")
if "google.colab" in sys.modules and not os.path.exists("ml"):
    # Colab: fetch the repository (replace with your GitHub URL) and install the pinned dependencies
    subprocess.run(["git", "clone", "{{GITHUB_URL}}", "repo"], check=False)
    os.chdir("repo/app") if os.path.exists("repo/app") else os.chdir("repo")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.lock"], check=False)
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")                      # run from app/ so that `import ml` and data/ are found
sys.path.insert(0, os.getcwd())

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from ml import config as C, data as D, stats as S, prep as PR, cv as CV, train as T, evaluate as E, explain as X, advisory as A, features as F, monitor as M
from ml.models import REGISTRY, build_model
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
GREEN, GOLD, RED = "#0f7a55", "#e2a72e", "#d9473f"
""")

# ------------------------------------------------------------------------------------------------ A
md(r"""
## A. Data collection  (2 marks)
Real, domain-specific data — **not** a textbook dataset. Four public sources joined by district and year:

| Data | Source | Licence |
|---|---|---|
| District rice area, production, yield, irrigation, 1990–2015 | ICRISAT District Level Database (doi:10.17632/ywp3y5j9vv.1) | CC BY 4.0 |
| District rice yields 2016–2022 | DES Crop-wise APY via India Data Portal | Govt. of India open data |
| Daily rainfall (0.25°) and Tmax/Tmin, 1990–2025 + 2026 real-time | IMD Pune gridded data | IMD terms |
| District boundaries | geoBoundaries IND ADM2 | ODbL 1.0 |

**Label.** Reference yield = mean of the best 5 of the previous 7 years. anomaly % = (yield − reference)/reference × 100. **Failure = anomaly ≤ −20 %.**
Weather is summarised for four growth stages (pre 1–30 Jun, early Jul, mid 1 Aug–15 Sep, late 16 Sep–31 Oct): rain, rainy days, dry spell, heat days, warm nights, GDD, water balance, and the SPEI drought index.
""")
code(r"""
P = D.panel()                                    # district x year panel: labels + features, 1990-2026
lab = D.labelled()                               # rows that have a published yield (the only usable rows)
print(f"{P.dist_code.nunique()} districts, {P.state.nunique()} states, {len(P):,} district-years, {len(lab):,} labelled, "
      f"failure rate {lab.failure.mean():.1%}")
dic = pd.DataFrame(D.dictionary())              # attribute dictionary computed live from the data
dic[["name", "description", "unit", "role", "dtype", "min", "max", "mean", "missing_pct"]].head(40)
""")
code(r"""
# Properties of the attributes by role (how many columns of each kind) and the columns that the deployed model uses
print(dic.role.value_counts().to_string())
print("\nFeatures used by the deployed model:", len(D.default_features()))
dic[dic.used_by_champion][["name", "description", "unit"]].head(15)
""")

# ------------------------------------------------------------------------------------------------ B
md(r"""
## B. Descriptive statistics  (2 marks)
17 statistical measures per variable (count, missing %, mean, median, mode, std, variance, min, Q1, Q3, IQR, max, range, CV %, skewness, kurtosis, IQR outliers).
""")
code(r"""
vars_ = ["yield_kgha", "anomaly_pct", "mid_rain", "mid_dry_spell", "mid_heat_days", "cum_mid_spei", "irrig_lag", "failure"]
res = S.describe(vars_, "none")
table = pd.DataFrame({v: res["variables"][v]["overall"] for v in vars_}).round(3)
table
""")
code(r"""
# Inferences generated from the numbers (rule-based, auditable)
for v in vars_:
    print(f"\n{v}")
    for line in res["variables"][v]["inference"]:
        print("  -", line)
""")
code(r"""
# Statistics by group: the same variable by irrigation band shows why irrigation matters
S.describe(["mid_rain", "anomaly_pct"], "irrigation")["variables"]["anomaly_pct"]["groups"]
pd.DataFrame(S.describe(["anomaly_pct"], "irrigation")["variables"]["anomaly_pct"]["groups"]).T[["count", "mean", "median", "std", "skew"]].round(2)
""")
md(r"""
**Inferences.** (1) Rain and dry-spell variables are right-skewed with heavy tails: a few seasons are extreme, so outliers are **kept** (they are real weather, not errors).
(2) The failure class is ~14 % — heavily imbalanced, so accuracy is misleading; PR-AUC and recall are the right metrics.
(3) Coefficient of variation is high for rain and dry spells: climates differ enormously between districts, so district-relative features (z-scores, SPEI) are used.
(4) Irrigation matters for *how often* a district fails: 8.9 % of irrigated-district seasons failed vs 15.5 % rainfed and 17.4 % partially irrigated (mean anomaly is similar across bands because each district's anomaly is measured against its own reference). This motivates interaction features (irrigation gap × stress).
""")

# ------------------------------------------------------------------------------------------------ C
md(r"""
## C. Data exploration and visualisation  (2 marks)
Five Python visualisations, each with an inference. The same data are exported as `bi_export.csv` for the **BI tool** (Looker Studio / Power BI) — see the Explore page of the app.
""")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
# 1) Histogram of mid-stage rain split by outcome
for f, c, n in [(0, GREEN, "normal"), (1, RED, "failure")]:
    ax[0].hist(lab.loc[lab.failure == f, "mid_rain"].dropna(), bins=40, alpha=.6, color=c, label=n, density=True)
ax[0].set(title="1. Mid-stage rain: failed vs normal", xlabel="rain 1 Aug-15 Sep (mm)"); ax[0].legend()
# 2) Box plot of the failure anomaly by state (largest states)
top = lab.state.value_counts().head(8).index
lab[lab.state.isin(top)].boxplot(column="anomaly_pct", by="state", ax=ax[1], rot=45, grid=False); ax[1].set(title="2. Yield anomaly by state", xlabel="", ylabel="anomaly %"); plt.sca(ax[1]); plt.suptitle("")
# 3) Scatter + trend: drought index vs yield anomaly
d = lab[["cum_mid_spei", "anomaly_pct"]].dropna(); s = d.sample(2500, random_state=0)
ax[2].scatter(s.cum_mid_spei, s.anomaly_pct, s=6, alpha=.3, color=GREEN); m, b = np.polyfit(d.cum_mid_spei, d.anomaly_pct, 1)
xs = np.array([d.cum_mid_spei.min(), d.cum_mid_spei.max()]); ax[2].plot(xs, m * xs + b, color=GOLD, lw=3)
ax[2].set(title=f"3. SPEI vs anomaly (r = {np.corrcoef(d.cum_mid_spei, d.anomaly_pct)[0,1]:.2f})", xlabel="cumulative SPEI to 15 Sep", ylabel="anomaly %")
plt.tight_layout(); plt.show()
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
# 4) Correlation heat-map of the key variables
cols = ["mid_rain", "mid_dry_spell", "mid_heat_days", "mid_tmax", "cum_mid_spei", "irrig_lag", "hist_fail", "lag_anom", "anomaly_pct"]
c = lab[cols].corr(); im = ax[0].imshow(c, cmap="RdYlGn", vmin=-1, vmax=1); ax[0].set_xticks(range(len(cols)), cols, rotation=60, ha="right"); ax[0].set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)): ax[0].text(j, i, f"{c.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
ax[0].set_title("4. Correlation matrix"); ax[0].grid(False); plt.colorbar(im, ax=ax[0], fraction=.04)
# 5) Failure rate by year: failures cluster in time (droughts hit many districts at once)
fy = lab.groupby("year").failure.mean(); ax[1].bar(fy.index, fy.values, color=[RED if v > .25 else GREEN for v in fy.values]); ax[1].set(title="5. Share of districts failing, by year", ylabel="failure rate")
plt.tight_layout(); plt.show()
print("Worst years:", fy.sort_values(ascending=False).head(4).round(2).to_dict())
""")
md(r"""
**Inferences.** (1) Failed seasons have lower flowering-stage rain (median 307 mm vs 340 mm) but the distributions overlap heavily — rain alone is a weak signal. (2) The anomaly distribution differs sharply across states — one national model has to cope with very different climates.
(3) SPEI correlates positively with yield anomaly, but weakly (r = 0.13) at the single-variable level, so no single weather variable explains failure; combinations of stress and district history are needed.
(4) Many stage variables are strongly inter-correlated (redundant), so linear models become unstable while trees are unaffected. (5) The share of failing districts swings from about 4 % to 40 % across years (worst: 2002): failures are clustered in time, consistent with widespread droughts.

**BI tool.** `app/data/bi_export.csv` (also downloadable from the app) is loaded into Looker Studio: a state map of failure rate, failure-by-year bars, a rain-vs-anomaly scatter and a state filter — screenshots go in the PDF report.
""")

# ------------------------------------------------------------------------------------------------ D
md(r"""
## D. Data preparation / pre-processing  (2 marks)
Each operation has a stated reason (also shown live on the Prepare page): keep labelled rows → drop sparse features → impute → (optional) winsorise → (optional) scale.
Machine-learning techniques used: **model-based imputation** (Iterative imputer), **PCA** for dimensionality reduction and **K-means clustering** to label districts into agro-climatic zones.
""")
code(r"""
steps = {"labelled_only": True, "drop_sparse": True, "sparse_threshold": 0.4, "impute": "iterative", "winsorise": True, "scale": "standard", "variable": "mid_rain"}
r = PR.preview(steps)
for l in r["log"]:
    print(f"{l['step']:<42} rows={l['rows']:>6,}  " + (f"missing={l['missing_cells']:>7,}  " if 'missing_cells' in l else "") + f"\n    why: {l['reason']}")
""")
code(r"""
# Which imputer recovers hidden values best?  Hide 5 % of known values, impute, compare to the truth (RMSE in std units)
for m in ["median", "knn", "iterative"]:
    out = PR.preview({**steps, "impute": m, "winsorise": False, "scale": "none"})
    print(f"{m:<10} masked-value RMSE = {[l['masked_rmse_std_units'] for l in out['log'] if 'masked_rmse_std_units' in l][0]:.3f} std")
""")
code(r"""
# PCA: how many components carry 90 % of the variance of the stage-weather features?
p = PR.pca()
print(f"{p['n_features']} features -> {p['components_for_90pct']} components explain 90 % of the variance")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].bar(range(1, 11), p["explained"], color=GREEN); ax[0].plot(range(1, 11), p["cumulative"], color=GOLD, marker="o"); ax[0].set(title="Scree plot", xlabel="component", ylabel="variance share")
pts = pd.DataFrame(p["points"]); ax[1].scatter(pts.x, pts.y, c=np.where(pts.color == 1, RED, GREEN), s=5, alpha=.4); ax[1].set(title="PC1 vs PC2 (red = failure)")
plt.tight_layout(); plt.show()
# K-means: districts clustered by 1990-2004 climate only (no yield => no leakage)
c = PR.cluster(3, "kmeans"); print("silhouette:", round(c["silhouette"], 3), "zone sizes:", c["sizes"]); pd.DataFrame(c["profiles"])
""")
md(r"""
**Why these choices.** Imputation is fitted on training data only in the modelling pipeline (the preview here is exploratory). Winsorising/scaling are optional because tree models ignore them but KNN/SVM/MLP/logistic regression need them.
Imputation quality (hide 5 % of known values and re-impute): median RMSE 1.06 std, KNN 0.81, iterative (model-based) 0.40 — the ML imputer recovers hidden values best. PCA shows that 8 components hold 90 % of the weather information of the 27 stage features, i.e. heavy redundancy; failed seasons overlap normal ones in PC space, so a simple linear cut is insufficient. K-means zones use climate only, so they cannot leak the label; the silhouette peaks at k = 3 (0.364) and falls for larger k.
""")

# ------------------------------------------------------------------------------------------------ E
md(r"""
## E. Data splitting and cross-validation  (2 marks)
Six strategies on the same rows (years ≤ 2015 — the 2016–2022 holdout is never touched): random hold-out, K-Fold, Stratified K-Fold, Group K-Fold by district, Group K-Fold by year and **forward-chaining** (train on the past, test on later years).
""")
code(r"""
pool = D.labelled().query("year <= 2015")
feats = D.default_features()
res = CV.compare_strategies(pool, feats, "rf_clf", {"n_estimators": 120, "min_samples_leaf": 10, "max_features": 0.2}, "clf", list(CV.STRATEGIES))
tab = pd.DataFrame({k: {"mean PR-AUC": v["mean"], "sd": v["sd"], "train PR-AUC": v["train_mean"], "gap": v["gap"]} for k, v in res["strategies"].items()}).T.round(3)
display(tab)
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, (k, v) in enumerate(res["strategies"].items()):
    sc = [f["test_PR-AUC"] for f in v["folds"]]; ax.boxplot(sc, positions=[i], widths=.5); ax.scatter([i] * len(sc), sc, color=GOLD, zorder=3)
ax.set_xticks(range(len(res["strategies"])), [v["label"] for v in res["strategies"].values()], rotation=20, ha="right"); ax.set_ylabel("PR-AUC"); plt.tight_layout(); plt.show()
for line in res["comment"]: print("-", line)
""")
md(r"""
**Comment on the comparison.** Random hold-out, K-Fold and Stratified K-Fold report PR-AUC ≈ 0.55–0.64 for the random forest, whereas year-blocked CV and forward-chaining give ≈ 0.43–0.44 (the base rate is only ≈ 0.14): random folds are **optimistic** because districts and years that share weather appear on both sides of the split.
Forward-chaining is therefore the honest choice and is used for all tuning and final evaluation. Group-by-district (0.640) is about equal to plain K-Fold (0.636), so unseen *districts* are not harder — it is the *time/weather overlap* that inflates the random score. Forward-chaining also has the largest fold-to-fold spread (sd 0.14): single-year results are noisy.
""")

# ------------------------------------------------------------------------------------------------ F
md(r"""
## F. Model implementation and tuning  (6 marks)
**Protocol.** Train on years ≤ 2015, test on the unseen years 2016–2022. Hyper-parameters are tuned **only** on the training years with forward-chaining inner validation.

### Mathematical models
* **Logistic regression (classification):** $P(y=1\mid x)=\sigma(w^\top x+b)$, trained by minimising $-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]+\tfrac1{2C}\|w\|^2$.
* **Decision tree (CART):** greedily choose the split maximising impurity decrease $\Delta=I(t)-\tfrac{n_L}{n}I(t_L)-\tfrac{n_R}{n}I(t_R)$ with Gini $I=1-\sum_kp_k^2$.
* **Random forest (ensemble, bagging):** $\hat f(x)=\frac1B\sum_{b=1}^BT_b(x)$, each tree on a bootstrap sample with random feature subsets; variance $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$ falls as trees decorrelate.
* **Gradient boosting / XGBoost (ensemble, boosting):** $F_m=F_{m-1}+\eta h_m$ where $h_m$ fits the negative gradient $r_{im}=-\partial L/\partial F(x_i)$; XGBoost adds a regularised objective $\sum_i\ell+\sum_k[\gamma T_k+\tfrac12\lambda\|w_k\|^2]$.
* **Ridge / Lasso (regression):** $\min_\beta\sum_i(y_i-x_i^\top\beta)^2+\alpha\|\beta\|_2^2$ (L2) or $+\alpha\|\beta\|_1$ (L1).
* **K-means (clustering):** $\min_C\sum_{c}\sum_{x\in C_c}\|x-\mu_c\|^2$; **PCA:** eigen-decomposition of the covariance $\Sigma=V\Lambda V^\top$.
* **SPEI:** $D=P-\mathrm{PET}$, $F(D)=[1+(\alpha/(D-\gamma))^\beta]^{-1}$, $\mathrm{SPEI}=\Phi^{-1}(F(D))$.
""")
code(r"""
# Train a ladder of model families on identical data and identical validation
configs = [("logreg", {}), ("nb", {}), ("dt_clf", {}), ("rf_clf", {"n_estimators": 300}), ("et_clf", {}), ("gb_clf", {}), ("xgb_clf", {}), ("lgb_clf", {}), ("mlp_clf", {})]
rows, runs = [], {}
for key, params in configs:
    run = T.run_training(T.TrainConfig(task="clf", model=key, params=params))
    runs[key] = run
    rows.append({"model": run["label"], "family": run["family"], "train PR-AUC": run["metrics_train"]["PR-AUC"], "test PR-AUC": run["metrics_test"]["PR-AUC"],
                 "test ROC-AUC": run["metrics_test"]["ROC-AUC"], "Brier": run["metrics_test"]["Brier"], "sec": run["seconds"]})
ladder = pd.DataFrame(rows).sort_values("test PR-AUC", ascending=False).round(3)
print("base rate (no-skill PR-AUC):", round(runs["rf_clf"]["metrics_test"]["base_rate"], 3)); ladder
""")
code(r"""
# Hyper-parameter tuning: Optuna (TPE) on XGBoost, validated by forward-chaining inside the training years
tuned = T.run_training(T.TrainConfig(task="clf", model="xgb_clf", tuner="optuna", budget=20))
print("best params:", tuned["best_params"])
print("test PR-AUC  default:", round(tuned["metrics_default_params_test"]["PR-AUC"], 3), "-> tuned:", round(tuned["metrics_test"]["PR-AUC"], 3))
tr = pd.DataFrame(tuned["trials"]); plt.figure(figsize=(8, 3.2)); plt.scatter(tr.trial, tr.score, color=GREEN); plt.plot(tr.trial, tr.score.cummax(), color=GOLD, lw=3)
plt.xlabel("trial"); plt.ylabel("inner-CV PR-AUC"); plt.title("Optuna tuning trace"); plt.show()
""")
code(r"""
# Regression of the yield anomaly (%) and clustering are also implemented; regression is the harder problem
rrows = []
for key in ["linreg", "ridge", "lasso", "dt_reg", "rf_reg", "xgb_reg", "lgb_reg"]:
    run = T.run_training(T.TrainConfig(task="reg", model=key))
    rrows.append({"model": run["label"], "test MAE": run["metrics_test"]["MAE"], "test RMSE": run["metrics_test"]["RMSE"], "test R2": run["metrics_test"]["R2"]})
pd.DataFrame(rrows).round(3)
""")
md(r"""
### Critical analysis of the experiments
* **All sensible models land close together on unseen years**: PR-AUC ≈ 0.20–0.22 (base rate 0.097, i.e. about twice chance) for logistic regression, random forest, boosting, extra trees and the MLP. Ensembles are nominally best (LightGBM 0.219, RF 0.212, XGBoost 0.211) but the gaps are within noise; logistic regression is only ≈ 0.01–0.02 behind.
* **Ensembles clearly beat a single tree** (0.169): averaging (bagging) or sequential residual fitting (boosting) cuts variance. **Naive Bayes is worst** (0.128) because its independence assumption is badly violated by correlated stage features.
* **Tuning did not transfer.** Optuna raised the inner-CV score, but on the unseen years XGBoost went from 0.211 (defaults) to 0.210 — with ~10 k noisy labels and a shift between training and test eras, hyper-parameters are not the bottleneck. The champion was chosen on 2000–2004 validation years, not on this test.
* **Regression of the anomaly size is hard** (R² ≈ 0 on unseen years): the yield *level* is explained by district history, but the weather-driven *shock* is noisy. Classification of failure is the actionable framing.
* Accuracy is not reported as the headline: with 14 % failures "always normal" is 86 % accurate.
""")

# ------------------------------------------------------------------------------------------------ G
md(r"""
## G. Model evaluation  (8 marks)
The deployed **champion** (Random Forest, 79 features) is evaluated with forward-chaining predictions: each year *t* is predicted by a model trained only on years < *t*.
Years 2005–2015 are the development test; **2016–2022 is the unseen holdout** (official DES yields never used for any choice).
""")
code(r"""
pr = pd.read_parquet(C.DATA_DIR / "predictions_holdout.parquet").rename(columns={"failure": "y"})
hold, dev = pr[pr.year >= 2016], pr[pr.year <= 2015]
for name, d in [("dev test 2005-2015", dev), ("UNSEEN holdout 2016-2022", hold)]:
    s = E.clf_scores(d.y, d.p); ci = E.bootstrap(d.y, d.p, E.roc_auc_score)
    print(f"{name:<26} n={len(d):>5}  ROC-AUC {s['ROC-AUC']:.3f} (95% CI {ci[0]:.3f}-{ci[1]:.3f})  PR-AUC {s['PR-AUC']:.3f}  Brier {s['Brier']:.3f}  base rate {s['base_rate']:.3f}")
cm = E.confusion(hold.y, hold.p, 0.20); print("\nConfusion matrix @ threshold 0.20 on the unseen holdout:", {k: cm[k] for k in ["tn", "fp", "fn", "tp"]})
print({k: round(cm[k], 3) for k in ["accuracy", "precision", "recall", "specificity", "f1"]})
""")
code(r"""
from sklearn.metrics import roc_curve, precision_recall_curve, ConfusionMatrixDisplay
fig, ax = plt.subplots(1, 4, figsize=(19, 3.9))
ConfusionMatrixDisplay.from_predictions(hold.y, hold.p >= .20, display_labels=["normal", "failure"], ax=ax[0], colorbar=False, cmap="Greens"); ax[0].set_title("Confusion matrix (thr 0.20)"); ax[0].grid(False)
f, t, _ = roc_curve(hold.y, hold.p); ax[1].plot(f, t, color=GREEN, lw=3); ax[1].plot([0, 1], [0, 1], "--", color="gray"); ax[1].set(title="ROC curve", xlabel="false-positive rate", ylabel="recall")
p_, r_, _ = precision_recall_curve(hold.y, hold.p); ax[2].plot(r_, p_, color=GREEN, lw=3); ax[2].axhline(hold.y.mean(), ls="--", color="gray"); ax[2].set(title="Precision-recall", xlabel="recall", ylabel="precision")
cur = E.curves(hold.y, hold.p)["calibration"]; ax[3].plot(cur["pred"], cur["true"], "o-", color=GREEN); ax[3].plot([0, .6], [0, .6], "--", color="gray"); ax[3].set(title="Calibration", xlabel="predicted P", ylabel="observed rate")
plt.tight_layout(); plt.show()
""")
code(r"""
# By year and by irrigation band: is performance stable and fair?
by_year = pd.DataFrame(E.breakdown(hold, "year", 0.20)).round(3); display(by_year)
print("\nFairness by irrigation band:"); pd.DataFrame(M.fairness()["by_irrigation"]).round(3)
""")
code(r"""
# Comparative analysis with another machine-learning model: champion RF vs XGBoost, same unseen seasons, paired bootstrap + McNemar
xg = runs["xgb_clf"]["_frame"].merge(hold[["dist_code", "year", "p"]].rename(columns={"p": "p_rf"}), on=["dist_code", "year"])
cmp_ = E.compare(xg.y, xg.p_rf, xg.p, 0.20)
print("RF  PR-AUC:", round(E.clf_scores(xg.y, xg.p_rf)["PR-AUC"], 3), "| XGB PR-AUC:", round(E.clf_scores(xg.y, xg.p)["PR-AUC"], 3))
print("PR-AUC diff (XGB-RF) 95% CI:", np.round(cmp_["pr_auc_diff_ci"], 3), "-> significant?", cmp_["pr_significant"])
print("McNemar:", cmp_["mcnemar"])
""")
code(r"""
# Explainability: TreeSHAP on the champion
ch = A.champion()["clf"]; sample = D.labelled().sample(600, random_state=0)
imp = X.global_importance(ch, "rf_clf", sample[D.default_features()], sample.failure, "clf")
pd.DataFrame(imp["items"][:12])[["feature", "importance", "description"]].round(4)
""")
md(r"""
**Evaluation summary.**
* *Strengths:* real insurance-style label; early (information known by 15 Sep); leakage-safe validation; explainable (SHAP); ROC-AUC ≈ 0.81 on the 2005–2015 development test, flagging ≈ 8 in 10 real failures at the Amber threshold.
* *Limitations:* on the newer **unseen 2016–2022 holdout** performance drops (ROC-AUC ≈ 0.73; recall ≈ 47 % at the same threshold, precision ≈ 21 %) — regime change in data and policy; district averages hide field-level failures; no soil/pest/flood data; fixed calendar stages; anomaly-size regression has R² ≈ 0.
* *Comparison:* RF and XGBoost are statistically indistinguishable on PR-AUC (paired-bootstrap interval for the difference, −0.008 to +0.017, includes 0). At the fixed 0.20 threshold XGBoost makes more correct decisions (McNemar p = 0.03), so the picture is mixed. The RF was chosen *before* seeing the holdout (on 2000–2004 validation years); switching to XGBoost now because it looks slightly better on the holdout would leak the test set into the choice, so the RF stays the champion.
""")

# ------------------------------------------------------------------------------------------------ H
md(r"""
## H. Deployment  (4 marks)
The model is deployed as a **FastAPI service + React front end in one Docker image** on Hugging Face Spaces (free: 2 vCPU, 16 GB RAM). Why this host: free web tiers with 512 MB RAM cannot train XGBoost or compute SHAP, and static hosts cannot run scikit-learn.

* **Scalability** — prediction is a single forest evaluation (~50–250 ms); training is isolated in a job queue (2 concurrent jobs, 90 s cap, per-IP rate limit, results cached by configuration hash); the API is stateless so instances can be replicated, with shared state (run store, feedback) moving to Redis/Postgres.
* **Reliability** — `/health` and `/metrics`, startup self-test, strict Pydantic validation, versioned model + data hash, CI tests (leakage, API contract, latency) before every deploy, daily keep-warm ping, last-good-data fallback if the weather refresh fails.
* **Ethics** — advice not decision (human in the loop); unequal error costs made explicit via a cost slider; no personal data (location computed in the browser); SHAP reasons for transparency; fairness audit by state and irrigation band; drift monitor (PSI); data licences attributed.
""")
code(r"""
# Demonstrate the production prediction path: raw inputs -> recomputed features -> model -> advice (what POST /api/predict does)
import time
t0 = time.time()
feats, info = F.district_features(1, 2026, shift=19, duration="long", irrig=0.15)      # Durg: sown 20 Jun, long-duration variety, rainfed
sc = A.score(feats, 1, 2026, area_ha=2, price_quintal=A.DEFAULT_MSP_PER_QUINTAL)
print(f"P(failure) = {sc['p_failure']:.1%} -> {sc['risk']}   expected loss Rs {sc['expected_loss_rupees']:,.0f} for 2 ha   ({(time.time()-t0)*1000:.0f} ms)")
print(*A.actions(feats, sc['p_failure']), sep="\n- ")
""")
code(r"""
# Monitoring: data drift of 2026 inputs vs the training years (PSI) and the model card numbers
dr = M.drift(2026); print(f"{dr['n_major']} major / {dr['n_moderate']} moderate shifts among {len(dr['items'])} features")
pd.DataFrame(dr["items"][:8])[["feature", "psi", "status"]].round(3)
""")

# ------------------------------------------------------------------------------------------------ I
md(r"""
## I. Presentation and viva
The live app (`{{APP_URL}}`) walks through A → I; slides, poster and article are in `deliverables/`. Likely viva questions and short answers are in `deliverables/VIVA_NOTES.md`.

**One-sentence story.** *Weather stress at four growth stages, plus a district's own history and irrigation, predicts rice crop failure months before yields are published — validated honestly on years the model has never seen, with the weaknesses reported rather than hidden.*
""")
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = APP / "notebooks" / "Rice_EWS_A_to_I.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
