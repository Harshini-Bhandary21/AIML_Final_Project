"""Step 5d: second improvement round for BOTH the failure classifier and the yield-anomaly regression.

Leakage rules (README "Leakage safeguards") are kept:
  * every feature uses same-season weather (known by 15 Sep) or yields from strictly earlier years;
  * weather standardisation and SPEI use 1990-2004 only; zones never use yield;
  * KEEP/DROP decisions and all tuning use an inner forward-chaining validation on 2000-2004 (train on years < t);
  * the 2005-2015 test is forward-chaining and is only REPORTED, never used to choose;
  * calibration is fitted on the 2000-2004 out-of-fold predictions only;
  * 2016-2022 (DES APY yields) is an untouched final holdout.
Outputs: outputs/table_ablation_v2.csv, outputs/table_final_v2.csv, outputs/final_model_v2.json,
         outputs/IMPROVEMENT_NOTES.md (written by the notes step), outputs/v2_*.csv for the website/report.
Run:  python src/05d_improve_v2.py            (full run, ~20-40 min)
"""
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score, recall_score, precision_score)
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"
VAL = [2000, 2001, 2002, 2003, 2004]
TEST = list(range(2005, 2016))
RECENT = list(range(2016, 2023))
SEEDS = [42, 7, 123, 2024, 99]
SEED3 = (42, 7, 123)
AMBER, RED = 0.20, 0.40


def mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


M, B5, B8, WD = mod("05_models"), mod("05b_improved_model"), mod("08b_forecast_improved"), mod("02_district_weather")
log = lambda *a: print(*a, flush=True)


# ----------------------------------------------------------------------------- features
def add_features(P):
    """Add candidate feature groups to the 08b panel (1990-2026). Returns (P, groups)."""
    P = P.copy()
    key = list(zip(P.dist_code, P.year))
    look = lambda col: dict(zip(key, P[col]))
    # neighbours: 5 nearest district centroids
    meta = P.drop_duplicates("dist_code")[["dist_code", "state", "district"]]
    mt = [x for x in WD.match(meta.rename(columns={"district": "district"}), WD.load_polygons()) if x[3] is not None]
    cen = pd.DataFrame({"c": [int(x[0]) for x in mt], "x": [x[6].centroid.x for x in mt], "y": [x[6].centroid.y for x in mt]}).set_index("c")
    xy = cen[["x", "y"]].values; codes = cen.index.values
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1); np.fill_diagonal(d2, np.inf)
    nb = {codes[i]: codes[np.argsort(d2[i])[:5]] for i in range(len(codes))}
    SP = []
    for c in ["cum_mid_spei", "mid_spei", "z_mid_rain", "z_cum_mid_wbal", "z_mid_heat_days", "z_mid_dry_spell"]:
        L = look(c)
        P["nb_" + c] = [np.nanmean([L.get((n, t), np.nan) for n in nb.get(dc, [])]) if dc in nb else np.nan for dc, t in key]
        SP.append("nb_" + c)
    # interactions with irrigation gap and compound stress
    gap = 1 - P.irrig_lag.fillna(P.irrig_lag.median())
    P["ix_spei_gap"] = gap * (-P.cum_mid_spei)
    P["ix_dry_gap"] = gap * P.z_mid_dry_spell
    P["ix_heat_gap"] = gap * P.z_mid_heat_days
    P["ix_deficit_heat"] = (-P.z_mid_rain).clip(lower=0) * P.z_mid_heat_days.clip(lower=0)
    P["ix_state_gap"] = gap * P.st_dry_cum_mid_spei
    IX = ["ix_spei_gap", "ix_dry_gap", "ix_heat_gap", "ix_deficit_heat", "ix_state_gap"]
    # multi-scale water balance (standardised against the district's 1990-2004 climate)
    P["wb_2m"] = P.early_wbal + P.mid_wbal
    P["wb_15m"] = P.mid_wbal
    EXT = []
    for c in ["wb_2m", "wb_15m", "pre_wbal"]:
        ref = P[P.year.between(1990, 2004)].groupby("dist_code")[c].agg(["mean", "std"])
        P["zs_" + c] = (P[c] - P.dist_code.map(ref["mean"])) / P.dist_code.map(ref["std"]).replace(0, np.nan)
        EXT.append("zs_" + c)
    EXT += ["mid_heavy_rain_days", "early_heavy_rain_days"]
    # history (exact earlier years only)
    an, fl = look("anomaly_pct"), look("failure")
    P["lag3_anom"] = [an.get((c, t - 3), np.nan) for c, t in key]
    P["mean_anom_3y"] = [np.nanmean([an.get((c, t - k), np.nan) for k in (1, 2, 3)]) for c, t in key]
    P["fail_last5"] = [np.nanmean([fl.get((c, t - k), np.nan) for k in range(1, 6)]) for c, t in key]
    HI = ["lag3_anom", "mean_anom_3y", "fail_last5"]
    # target encoding with expanding means over strictly earlier years (district anomaly, state failure/anomaly)
    lab = P[P.failure.notna()][["dist_code", "state", "year", "failure", "anomaly_pct"]]
    def expanding(group_col, val_col):
        out = {}
        for g, sub in lab.groupby(group_col):
            yrs = sub.groupby("year")[val_col].agg(["sum", "count"]).sort_index()
            cs, cn = yrs["sum"].cumsum().shift(1), yrs["count"].cumsum().shift(1)
            for yr in range(1990, 2027):
                prev = yrs.index[yrs.index < yr]
                if len(prev): out[(g, yr)] = yrs.loc[prev, "sum"].sum() / yrs.loc[prev, "count"].sum()
        return out
    te_sf, te_sa, te_da = expanding("state", "failure"), expanding("state", "anomaly_pct"), expanding("dist_code", "anomaly_pct")
    P["te_state_fail"] = [te_sf.get((s, t), np.nan) for s, t in zip(P.state, P.year)]
    P["te_state_anom"] = [te_sa.get((s, t), np.nan) for s, t in zip(P.state, P.year)]
    P["te_dist_anom"] = [te_da.get((c, t), np.nan) for c, t in key]
    TE = ["te_state_fail", "te_state_anom", "te_dist_anom"]
    return P, {"spatial": SP, "interactions": IX, "extremes": EXT, "history": HI, "target_enc": TE}


# ----------------------------------------------------------------------------- models
def rf_clf(seed=42, leaf=10, mf=0.33, cw=None, n=500):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=n, min_samples_leaf=leaf, max_features=mf, class_weight=cw, random_state=seed, n_jobs=-1))


def brf_clf(seed=42):
    return make_pipeline(SimpleImputer(strategy="median"),
                         BalancedRandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features=0.33, sampling_strategy="all",
                                                        replacement=True, bootstrap=False, random_state=seed, n_jobs=-1))


LGB_BASE = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.6, reg_lambda=5.0, verbose=-1, n_jobs=-1)
MONO = {"cum_mid_spei": -1, "mid_spei": -1, "early_spei": -1, "pre_spei": -1, "irrig_lag": -1, "hist_fail": 1,
        "st_dry_cum_mid_spei": 1, "st_cum_mid_spei": -1, "nb_cum_mid_spei": -1, "nb_mid_spei": -1, "ix_spei_gap": 1,
        "fail_last5": 1, "te_state_fail": 1, "mid_dry_spell": 1, "z_mid_dry_spell": 1, "mid_heat_days": 1}


def lgb_clf(cols, seed=42, mono=False, params=None, focal=None, spw=1.0):
    p = {**LGB_BASE, **(params or {}), "random_state": seed, "scale_pos_weight": spw}
    if mono: p["monotone_constraints"] = [MONO.get(c, 0) for c in cols]
    if focal:
        p["objective"] = focal_obj(*focal)
    return lgb.LGBMClassifier(**p)


def focal_obj(gamma=2.0, alpha=0.5):
    def loss(y, x):
        p = 1 / (1 + np.exp(-x)); p = np.clip(p, 1e-7, 1 - 1e-7)
        return -(y * alpha * (1 - p) ** gamma * np.log(p) + (1 - y) * (1 - alpha) * p ** gamma * np.log(1 - p))
    def obj(y, x):
        h = 1e-3
        lp, l0, lm = loss(y, x + h), loss(y, x), loss(y, x - h)
        return (lp - lm) / (2 * h), np.maximum((lp - 2 * l0 + lm) / h ** 2, 1e-6)
    return obj


def proba(m, X):
    p = m.predict_proba(X)[:, 1] if not isinstance(m, lgb.LGBMClassifier) or not callable(m.get_params().get("objective")) \
        else 1 / (1 + np.exp(-m.predict(X, raw_score=True)))
    return p


def rf_reg(seed=42, leaf=10, mf=0.33):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=500, min_samples_leaf=leaf, max_features=mf, random_state=seed, n_jobs=-1))


def lgb_reg(seed=42, objective="regression", params=None, alpha=None):
    p = {**LGB_BASE, **(params or {}), "random_state": seed, "objective": objective}
    if alpha is not None: p["alpha"] = alpha
    return lgb.LGBMRegressor(**p)


# ----------------------------------------------------------------------------- evaluation
def chain(P, cols, make, years, target="failure", clip=None):
    """Forward-chaining predictions for `years` (train on labelled years < t)."""
    lab = P[P.failure.notna()]
    out = pd.Series(np.nan, index=P.index)
    for t in years:
        tr, te = lab[lab.year < t], P[P.year == t]
        y = tr[target].astype(int) if target == "failure" else tr[target].clip(*clip) if clip else tr[target]
        m = make().fit(tr[cols], y)
        out[te.index] = proba(m, te[cols]) if target == "failure" else m.predict(te[cols])
    return out


def clf_metrics(y, p, p_cal=None):
    y = np.asarray(y).astype(int); pc = p if p_cal is None else p_cal
    flag = pc >= AMBER
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, np.clip(pc, 0, 1)),
            "Recall@RA": recall_score(y, flag), "Precision@RA": precision_score(y, flag, zero_division=0), "Flagged@RA": flag.mean()}


def reg_metrics(y, yhat, ref=None, ylevel=None):
    r = {"MAE": mean_absolute_error(y, yhat), "RMSE": np.sqrt(mean_squared_error(y, yhat)), "R2": r2_score(y, yhat)}
    if ref is not None:
        r["R2_yield_level"] = r2_score(ylevel, ref * (1 + yhat / 100))
    return r


class Calibrator:
    """Platt or isotonic map fitted ONLY on 2000-2004 out-of-fold predictions."""
    def __init__(self, kind): self.kind = kind
    def fit(self, p, y):
        if self.kind == "platt": self.m = LogisticRegression().fit(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))[:, None], y)
        elif self.kind == "isotonic": self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self
    def __call__(self, p):
        if self.kind == "none": return p
        if self.kind == "platt": return self.m.predict_proba(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))[:, None])[:, 1]
        return self.m.predict(p)


def loyo_brier(p, y, yrs, kind):
    """Leave-one-validation-year-out Brier of a calibrator (choice uses validation years only)."""
    s = []
    for t in np.unique(yrs):
        tr, te = yrs != t, yrs == t
        s.append(brier_score_loss(y[te], Calibrator(kind).fit(p[tr], y[tr])(p[te]) if kind != "none" else p[te]))
    return float(np.mean(s))


def boot_ci(y, a, b, fn, n=1000, seed=0):
    """Paired bootstrap over district-years: CI of fn(y,a), fn(y,b) and of the difference b-a."""
    rng = np.random.default_rng(seed); y, a, b = map(np.asarray, (y, a, b)); N = len(y); ra, rb, rd = [], [], []
    for _ in range(n):
        i = rng.integers(0, N, N)
        if fn.__name__ in ("roc_auc_score", "average_precision_score") and y[i].min() == y[i].max(): continue
        va, vb = fn(y[i], a[i]), fn(y[i], b[i]); ra.append(va); rb.append(vb); rd.append(vb - va)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(ra), q(rb), q(rd)


rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))
rmse.__name__ = "rmse"


# ----------------------------------------------------------------------------- experiment
def main(quick=False):
    t0 = time.time()
    cache = OUT / "v2_panel.pkl"
    if cache.exists() and "--rebuild" not in sys.argv:
        P, groups = pd.read_pickle(cache)
    else:
        P, _ = B8.panel()
        P, groups = add_features(P)
        pd.to_pickle((P, groups), cache)
    log(f"panel {P.shape}, built in {time.time() - t0:.0f}s")
    base = B8.columns(P)
    lab = P.failure.notna()
    yv = P.loc[P.year.isin(VAL) & lab, "failure"].astype(int); yt = P.loc[P.year.isin(TEST) & lab, "failure"].astype(int)
    iv, it = yv.index, yt.index
    rows = []

    def run_clf(name, cols, make, step, seeds=None):
        seeds = seeds or SEED3
        """Mean over seeds of validation and test metrics (uncalibrated probability)."""
        mv, mt, pv_all, pt_all = [], [], [], []
        for sd in seeds:
            p = chain(P, cols, lambda: make(sd), VAL + TEST)
            pv_all.append(p[iv].values); pt_all.append(p[it].values)
            mv.append(clf_metrics(yv, p[iv].values)); mt.append(clf_metrics(yt, p[it].values))
        agg = lambda L, k: float(np.mean([x[k] for x in L]))
        r = {"task": "classification", "step": step, "variant": name, "n_features": len(cols),
             "val_PR-AUC": agg(mv, "PR-AUC"), "val_ROC-AUC": agg(mv, "ROC-AUC"),
             "test_ROC-AUC": agg(mt, "ROC-AUC"), "test_PR-AUC": agg(mt, "PR-AUC"), "test_Brier": agg(mt, "Brier"),
             "test_Recall@RA": agg(mt, "Recall@RA"), "test_PR-AUC_sd": float(np.std([x["PR-AUC"] for x in mt]))}
        rows.append(r)
        log(f"[clf] {step:12s} {name:42s} val PR {r['val_PR-AUC']:.3f} ROC {r['val_ROC-AUC']:.3f} | test PR {r['test_PR-AUC']:.3f} ROC {r['test_ROC-AUC']:.3f} ({time.time() - t0:.0f}s)")
        return r, np.mean(pv_all, 0), np.mean(pt_all, 0)

    # ---------- 1. baseline (current improved model)
    mk_base = lambda sd: rf_clf(sd)
    r_base, _, pt_base = run_clf("RF calibrated, step-5b features (current)", base, mk_base, "0 baseline")
    best_cols, best_val = list(base), r_base["val_PR-AUC"]
    # ---------- 2. feature groups, added one at a time; keep if validation PR-AUC improves
    for g in ["spatial", "interactions", "extremes", "history", "target_enc"]:
        cols = best_cols + [c for c in groups[g] if c not in best_cols]
        r, _, _ = run_clf(f"+ {g}", cols, mk_base, "1 features")
        keep = r["val_PR-AUC"] > best_val + 0.002
        r["kept"] = bool(keep)
        if keep: best_cols, best_val = cols, r["val_PR-AUC"]
    log("kept feature set:", len(best_cols), "features")
    feat = best_cols

    # ---------- 3. models on the selected features
    cands = {
        "RF (no re-weighting)": lambda sd: rf_clf(sd),
        "RF class_weight=balanced": lambda sd: rf_clf(sd, cw="balanced_subsample"),
        "Balanced RF (imblearn)": lambda sd: brf_clf(sd),
        "LightGBM": lambda sd: lgb_clf(feat, sd),
        "LightGBM + monotone constraints": lambda sd: lgb_clf(feat, sd, mono=True),
        "LightGBM focal loss": lambda sd: lgb_clf(feat, sd, focal=(2.0, 0.5)),
    }
    res = {}
    for name, mk in cands.items():
        r, pv, pt = run_clf(name, feat, mk, "2 models"); res[name] = (r, pv, pt)
    # soft voting and stacking (meta-model fitted on 2000-2004 out-of-fold predictions only)
    top = sorted(res, key=lambda k: -res[k][0]["val_PR-AUC"])[:2]
    pv_vote = np.mean([res[k][1] for k in top], 0); pt_vote = np.mean([res[k][2] for k in top], 0)
    meta = LogisticRegression().fit(np.column_stack([res[k][1] for k in top]), yv)
    pt_stack = meta.predict_proba(np.column_stack([res[k][2] for k in top]))[:, 1]
    pv_stack_cv = np.zeros(len(yv)); yrs_v = P.loc[iv, "year"].values
    for t in VAL:  # honest validation score for stacking: leave-one-year-out meta fit
        m_ = LogisticRegression().fit(np.column_stack([res[k][1][yrs_v != t] for k in top]), yv.values[yrs_v != t])
        pv_stack_cv[yrs_v == t] = m_.predict_proba(np.column_stack([res[k][1][yrs_v == t] for k in top]))[:, 1]
    for name, pv, pt in [(f"Soft vote: {top[0]} + {top[1]}", pv_vote, pt_vote), (f"Stack (logistic) of {top[0]} + {top[1]}", pv_stack_cv, pt_stack)]:
        mv, mt = clf_metrics(yv, pv), clf_metrics(yt, pt)
        r = {"task": "classification", "step": "2 models", "variant": name, "n_features": len(feat), "val_PR-AUC": mv["PR-AUC"], "val_ROC-AUC": mv["ROC-AUC"],
             "test_ROC-AUC": mt["ROC-AUC"], "test_PR-AUC": mt["PR-AUC"], "test_Brier": mt["Brier"], "test_Recall@RA": mt["Recall@RA"]}
        rows.append(r); res[name] = (r, pv, pt)
        log(f"[clf] 2 models     {name:42s} val PR {mv['PR-AUC']:.3f} | test PR {mt['PR-AUC']:.3f} ROC {mt['ROC-AUC']:.3f}")
    best_model = max(res, key=lambda k: res[k][0]["val_PR-AUC"])
    log("best model on validation:", best_model)

    # ---------- 4. Optuna tuning of LightGBM on validation years only (if a LightGBM variant is competitive)
    def objective(trial):
        prm = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True), "num_leaves": trial.suggest_int("num_leaves", 7, 63),
               "min_child_samples": trial.suggest_int("min_child_samples", 10, 120), "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.9),
               "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30, log=True), "n_estimators": trial.suggest_int("n_estimators", 150, 900)}
        mono = trial.suggest_categorical("monotone", [False, True])
        p = chain(P, feat, lambda: lgb_clf(feat, 42, mono=mono, params=prm), VAL)
        return average_precision_score(yv, p[iv])
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=15 if quick else 40)
    bp = dict(study.best_params); mono_b = bp.pop("monotone")
    r, pv, pt = run_clf(f"LightGBM tuned (Optuna, val PR {study.best_value:.3f})", feat, lambda sd: lgb_clf(feat, sd, mono=mono_b, params=bp), "3 tuning")
    res["LightGBM tuned"] = (r, pv, pt)
    # RF small grid on validation years
    best_rf = None
    for leaf in [5, 10, 20, 40]:
        for mf in [0.2, 0.33, 0.5]:
            p = chain(P, feat, lambda: rf_clf(42, leaf, mf), VAL); s = average_precision_score(yv, p[iv])
            if best_rf is None or s > best_rf[0]: best_rf = (s, leaf, mf)
    r, pv, pt = run_clf(f"RF tuned (leaf {best_rf[1]}, mf {best_rf[2]})", feat, lambda sd: rf_clf(sd, best_rf[1], best_rf[2]), "3 tuning")
    res["RF tuned"] = (r, pv, pt)
    final_name = max(["LightGBM tuned", "RF tuned", best_model], key=lambda k: res[k][0]["val_PR-AUC"])
    log("FINAL classifier (chosen on validation):", final_name)
    if final_name == "LightGBM tuned": mk_final = lambda sd: lgb_clf(feat, sd, mono=mono_b, params=bp); final_desc = {"type": "lightgbm", "monotone": mono_b, "params": bp}
    elif final_name == "RF tuned": mk_final = lambda sd: rf_clf(sd, best_rf[1], best_rf[2]); final_desc = {"type": "rf", "leaf": best_rf[1], "mf": best_rf[2]}
    else:
        mk_final = cands.get(final_name, lambda sd: rf_clf(sd)); final_desc = {"type": "candidate", "name": final_name}

    # ---------- 5. calibration chosen by leave-one-year-out Brier on validation years
    _, pv_f, pt_f = res[final_name]
    yv_a, yrs = yv.values, P.loc[iv, "year"].values
    briers = {k: loyo_brier(pv_f, yv_a, yrs, k) for k in ["none", "platt", "isotonic"]}
    cal_kind = min(briers, key=briers.get)
    cal = Calibrator(cal_kind).fit(pv_f, yv_a) if cal_kind != "none" else Calibrator("none")
    log("calibration (val LOYO Brier):", {k: round(v, 4) for k, v in briers.items()}, "->", cal_kind)
    for kind in ["none", "platt", "isotonic"]:
        c = Calibrator(kind).fit(pv_f, yv_a) if kind != "none" else Calibrator("none")
        m = clf_metrics(yt, pt_f, c(pt_f))
        rows.append({"task": "classification", "step": "4 calibration", "variant": f"{final_name} + {kind}", "val_Brier_LOYO": briers[kind],
                     "test_ROC-AUC": m["ROC-AUC"], "test_PR-AUC": m["PR-AUC"], "test_Brier": m["Brier"], "test_Recall@RA": m["Recall@RA"], "kept": kind == cal_kind})
    # thresholds: F2-optimal on validation (reported next to the fixed a-priori 0.20 / 0.40 cut-offs)
    pvc = cal(pv_f); thr_f2 = M.best_threshold(yv_a, pvc)

    # ---------- 6. regression
    reg_rows = []
    yrv = P.loc[iv, "anomaly_pct"]; yrt = P.loc[it, "anomaly_pct"]
    ref_t, ylev_t = P.loc[it, "ref_t"], P.loc[it, "yield_kgha"]
    def run_reg(name, cols, make, step, clip=None, seeds=None):
        seeds = seeds or SEED3
        pvs, pts = [], []
        for sd in seeds:
            p = chain(P, cols, lambda: make(sd), VAL + TEST, target="anomaly_pct", clip=clip); pvs.append(p[iv].values); pts.append(p[it].values)
        pv, pt = np.mean(pvs, 0), np.mean(pts, 0)
        mv, mt = reg_metrics(yrv, pv), reg_metrics(yrt, pt, ref_t, ylev_t)
        r = {"task": "regression", "step": step, "variant": name, "n_features": len(cols), "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
             "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_R2": mt["R2"], "test_R2_yield_level": mt["R2_yield_level"],
             "test_RMSE_sd": float(np.std([rmse(yrt, x) for x in pts]))}
        rows.append(r); reg_rows.append((name, r, pv, pt))
        log(f"[reg] {step:12s} {name:42s} val RMSE {mv['RMSE']:.2f} R2 {mv['R2']:.3f} | test RMSE {mt['RMSE']:.2f} R2 {mt['R2']:.3f} (yield-level R2 {mt['R2_yield_level']:.3f})")
        return r, pv, pt
    rb, _, pt_rb = run_reg("RF regressor, step-5b features (current)", base, lambda sd: rf_reg(sd), "0 baseline")
    run_reg("RF regressor, selected features", feat, lambda sd: rf_reg(sd), "1 features")
    run_reg("LightGBM L2", feat, lambda sd: lgb_reg(sd), "2 models")
    run_reg("LightGBM Huber", feat, lambda sd: lgb_reg(sd, "huber", {"alpha": 15.0} if False else None, alpha=15.0), "2 models")
    run_reg("LightGBM quantile (median)", feat, lambda sd: lgb_reg(sd, "quantile", alpha=0.5), "2 models")
    run_reg("RF regressor, target clipped to [-60, 60]", feat, lambda sd: rf_reg(sd), "2 models", clip=(-60, 60))
    # hurdle: E[anom] = P(fail) * E[anom | fail] + (1 - P) * E[anom | no fail]
    def hurdle(years, sd):
        out = pd.Series(np.nan, index=P.index); labd = P[lab]
        for t in years:
            tr, te = labd[labd.year < t], P[P.year == t]
            pc = proba(mk_final(sd).fit(tr[feat], tr.failure.astype(int)), te[feat])
            f, nf = tr[tr.failure == 1], tr[tr.failure == 0]
            a = rf_reg(sd).fit(f[feat], f.anomaly_pct).predict(te[feat]); b = rf_reg(sd).fit(nf[feat], nf.anomaly_pct).predict(te[feat])
            out[te.index] = pc * a + (1 - pc) * b
        return out
    pvs, pts = [], []
    for sd in SEED3:
        h = hurdle(VAL + TEST, sd); pvs.append(h[iv].values); pts.append(h[it].values)
    pv, pt = np.mean(pvs, 0), np.mean(pts, 0); mv, mt = reg_metrics(yrv, pv), reg_metrics(yrt, pt, ref_t, ylev_t)
    r = {"task": "regression", "step": "2 models", "variant": "Hurdle: P(failure) x size, RF parts", "n_features": len(feat), "val_RMSE": mv["RMSE"], "val_R2": mv["R2"],
         "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_R2": mt["R2"], "test_R2_yield_level": mt["R2_yield_level"]}
    rows.append(r); reg_rows.append((r["variant"], r, pv, pt))
    log(f"[reg] 2 models     {r['variant']:42s} val RMSE {mv['RMSE']:.2f} R2 {mv['R2']:.3f} | test RMSE {mt['RMSE']:.2f} R2 {mt['R2']:.3f}")
    # Optuna for the LightGBM regressor family chosen by validation
    reg_best = min(reg_rows, key=lambda x: x[1]["val_RMSE"])
    def objr(trial):
        prm = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True), "num_leaves": trial.suggest_int("num_leaves", 7, 63),
               "min_child_samples": trial.suggest_int("min_child_samples", 10, 120), "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.9),
               "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30, log=True), "n_estimators": trial.suggest_int("n_estimators", 150, 900)}
        obj = trial.suggest_categorical("objective", ["regression", "huber"])
        p = chain(P, feat, lambda: lgb_reg(42, obj, prm, alpha=15.0 if obj == "huber" else None), VAL, target="anomaly_pct")
        return rmse(yrv, p[iv])
    sr = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)); sr.optimize(objr, n_trials=15 if quick else 30)
    bpr = dict(sr.best_params); obj_r = bpr.pop("objective")
    run_reg(f"LightGBM tuned ({obj_r}, Optuna)", feat, lambda sd: lgb_reg(sd, obj_r, bpr, alpha=15.0 if obj_r == "huber" else None), "3 tuning")
    reg_final = min(reg_rows, key=lambda x: x[1]["val_RMSE"])
    log("FINAL regressor (chosen on validation):", reg_final[0])

    # ---------- 7. final: 5 seeds, bootstrap CIs, 2016-2022 holdout
    pts = []
    for sd in SEEDS:
        p = chain(P, feat, lambda: mk_final(sd), TEST); pts.append(p[it].values)
    seed_pr = [average_precision_score(yt, x) for x in pts]; seed_roc = [roc_auc_score(yt, x) for x in pts]
    pt_fin = np.mean(pts, 0); ptc = cal(pt_fin)
    base_pts = [chain(P, base, lambda: rf_clf(sd), TEST)[it].values for sd in SEEDS]
    pt_base5 = np.mean(base_pts, 0)
    cis = {}
    for nm, fn in [("PR-AUC", average_precision_score), ("ROC-AUC", roc_auc_score)]:
        cis[nm] = boot_ci(yt.values, pt_base5, pt_fin, fn)
    cis["Brier"] = boot_ci(yt.values, pt_base5, ptc, brier_score_loss)
    rg_final_pred = reg_final[3]; rg_base_pred = pt_rb
    cis["RMSE"] = boot_ci(yrt.values, rg_base_pred, rg_final_pred, rmse)
    cis["R2"] = boot_ci(yrt.values, rg_base_pred, rg_final_pred, r2_score)
    # 2016-2022 holdout (DES APY), forward-chaining with all labelled years < t
    rec_idx = P.index[P.year.isin(RECENT) & lab]; yr_ = P.loc[rec_idx, "failure"].astype(int)
    p_rec = chain(P, feat, lambda: mk_final(42), RECENT)[rec_idx].values
    p_rec_base = chain(P, base, lambda: rf_clf(42), RECENT)[rec_idx].values
    rec = {"final": clf_metrics(yr_, p_rec, cal(p_rec)), "baseline": clf_metrics(yr_, p_rec_base)}
    final = {
        "classifier": final_name, "classifier_config": final_desc, "features": feat, "calibration": cal_kind,
        "thresholds": {"amber": AMBER, "red": RED, "f2_on_validation": thr_f2},
        "test_seed_mean_sd": {"PR-AUC": [float(np.mean(seed_pr)), float(np.std(seed_pr))], "ROC-AUC": [float(np.mean(seed_roc)), float(np.std(seed_roc))]},
        "test": clf_metrics(yt, pt_fin, ptc), "test_baseline": clf_metrics(yt, pt_base5),
        "bootstrap_95ci": {k: {"baseline": v[0], "new": v[1], "difference": v[2], "significant": bool(v[2][0] > 0 or v[2][1] < 0)} for k, v in cis.items()},
        "recent_2016_2022": rec, "regressor": reg_final[0], "regressor_test": {k: reg_final[1][k] for k in ["test_MAE", "test_RMSE", "test_R2", "test_R2_yield_level"]},
        "regressor_baseline_test": {k: rb[k] for k in ["test_MAE", "test_RMSE", "test_R2", "test_R2_yield_level"]},
        "lgb_params": bp, "lgb_monotone": mono_b, "rf_tuned": {"leaf": best_rf[1], "mf": best_rf[2]}, "reg_lgb_params": bpr, "reg_lgb_objective": obj_r,
        "groups": groups, "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(final, open(OUT / "final_model_v2.json", "w"), indent=1, default=float)
    pd.DataFrame(rows).round(4).to_csv(OUT / "table_ablation_v2.csv", index=False)
    # advisory levels with the calibrated final model on 2005-2015 (for the website/report)
    tt = P.loc[it, ["dist_code", "year", "state", "district", "failure", "anomaly_pct"]].copy(); tt["p"] = ptc
    tt["risk"] = np.where(tt.p >= RED, "Red", np.where(tt.p >= AMBER, "Amber", "Green"))
    lv = tt.groupby("risk").agg(district_years=("failure", "size"), actual_failures=("failure", "sum"))
    lv["failure_rate_in_level"] = lv.actual_failures / lv.district_years; lv["share_of_all_failures"] = lv.actual_failures / lv.actual_failures.sum()
    lv.reindex(["Red", "Amber", "Green"]).reset_index().round(4).to_csv(OUT / "table_advisory_levels_v2.csv", index=False)
    tt.groupby("year").apply(lambda g: pd.Series({"actual_failure_rate": g.failure.mean(), "flagged_red_or_amber": (g.risk != "Green").mean(),
        "recall_red_or_amber": g.failure[g.risk != "Green"].sum() / max(1, g.failure.sum())}), include_groups=False).round(4).to_csv(OUT / "table_by_year_v2.csv")
    a15 = tt[tt.year == 2015].sort_values("p", ascending=False).head(12).rename(columns={"p": "p_failure", "anomaly_pct": "actual_anomaly_pct", "failure": "actual_failure"})
    a15[["state", "district", "risk", "p_failure", "actual_anomaly_pct", "actual_failure"]].round(3).to_csv(OUT / "advisory_2015_v2.csv", index=False)
    log(json.dumps({k: final[k] for k in ["classifier", "calibration", "test", "test_baseline", "test_seed_mean_sd", "bootstrap_95ci", "recent_2016_2022",
                                          "regressor", "regressor_test", "regressor_baseline_test"]}, indent=1, default=float))
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    if "--quick" in sys.argv:
        SEED3 = (42,); SEEDS = [42, 7]
    main(quick="--quick" in sys.argv)
