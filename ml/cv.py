"""Cross-validation strategies and their comparison (rubric E).

All strategies are applied to the SAME labelled rows (years <= train_end, so the 2016-2022 holdout is never touched):
  * holdout_random   random 80/20 split
  * kfold            5-fold, shuffled
  * stratified       5-fold, keeps the failure share equal in every fold
  * group_district   5-fold where a district never appears in train and test together
  * group_year       5-fold where a whole year is held out (neighbouring districts share weather, so this blocks leakage)
  * forward          expanding window: train on years < t, test on a block of later years (what really happens in service)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split

from .models import build_model

STRATEGIES = {
    "holdout_random": "Random 80/20 hold-out",
    "kfold": "K-Fold (5, shuffled)",
    "stratified": "Stratified K-Fold (5)",
    "group_district": "Group K-Fold by district (5)",
    "group_year": "Group K-Fold by year (5)",
    "forward": "Forward-chaining by year (5 blocks)",
}


def splits(strategy: str, df: pd.DataFrame, task: str, seed: int = 42):
    """Yield (train_idx, test_idx) positional indices for the strategy."""
    n = len(df)
    idx = np.arange(n)
    y = df["failure"].values if task == "clf" else None
    if strategy == "holdout_random":
        a, b = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
        yield a, b
    elif strategy == "kfold":
        yield from KFold(5, shuffle=True, random_state=seed).split(idx)
    elif strategy == "stratified":
        yield from StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, df["failure"].astype(int) if task == "clf" else (df["anomaly_pct"] < -20))
    elif strategy == "group_district":
        yield from GroupKFold(5).split(idx, groups=df["dist_code"].values)
    elif strategy == "group_year":
        yield from GroupKFold(5).split(idx, groups=df["year"].values)
    elif strategy == "forward":
        yrs = np.sort(df["year"].unique())
        cut = yrs[len(yrs) // 2:]                              # test blocks come from the later half of the years
        blocks = np.array_split(cut, 5)
        for blk in blocks:
            tr, te = idx[df["year"].values < blk[0]], idx[np.isin(df["year"].values, blk)]
            if len(tr) and len(te):
                yield tr, te
    else:
        raise ValueError(strategy)


def score(task: str, y, pred) -> dict:
    if task == "clf":
        y = np.asarray(y).astype(int)
        if len(np.unique(y)) < 2:
            return {"ROC-AUC": np.nan, "PR-AUC": np.nan}
        return {"ROC-AUC": roc_auc_score(y, pred), "PR-AUC": average_precision_score(y, pred)}
    return {"RMSE": float(np.sqrt(mean_squared_error(y, pred))), "R2": r2_score(y, pred)}


def predict(model, X, task: str):
    return model.predict_proba(X)[:, 1] if task == "clf" else model.predict(X)


def compare_strategies(df: pd.DataFrame, feats: list[str], model_key: str, params: dict, task: str,
                       strategies: list[str], seed: int = 42, progress=None) -> dict:
    """Run every strategy; return per-fold scores, mean +/- sd and the train-vs-test gap."""
    target = "failure" if task == "clf" else "anomaly_pct"
    d = df.reset_index(drop=True)
    X, y = d[feats], d[target]
    main_metric = "PR-AUC" if task == "clf" else "RMSE"
    out = {}
    for si, s in enumerate(strategies):
        folds = []
        for k, (tr, te) in enumerate(splits(s, d, task, seed)):
            m = build_model(model_key, params, seed)
            m.fit(X.iloc[tr], y.iloc[tr].astype(int) if task == "clf" else y.iloc[tr])
            sc = score(task, y.iloc[te], predict(m, X.iloc[te], task))
            sc_tr = score(task, y.iloc[tr], predict(m, X.iloc[tr], task))
            folds.append({"fold": k + 1, "n_train": int(len(tr)), "n_test": int(len(te)),
                          "test_years": [int(d.year.iloc[te].min()), int(d.year.iloc[te].max())], **{f"test_{a}": float(b) for a, b in sc.items()},
                          **{f"train_{a}": float(b) for a, b in sc_tr.items()}})
            if progress:
                progress(f"{STRATEGIES[s]}: fold {k + 1}")
        arr = np.array([f[f"test_{main_metric}"] for f in folds], dtype=float)
        tr_arr = np.array([f[f"train_{main_metric}"] for f in folds], dtype=float)
        out[s] = {"label": STRATEGIES[s], "folds": folds, "metric": main_metric, "mean": float(np.nanmean(arr)), "sd": float(np.nanstd(arr)),
                  "train_mean": float(np.nanmean(tr_arr)), "gap": float(np.nanmean(tr_arr) - np.nanmean(arr))}
    return {"metric": main_metric, "strategies": out, "comment": comment(out, main_metric, task)}


def comment(res: dict, metric: str, task: str) -> list[str]:
    """Short readings of the comparison (higher is better for AUC, lower for RMSE)."""
    better = (lambda a, b: a > b) if task == "clf" else (lambda a, b: a < b)
    notes = []
    rnd = [res[k]["mean"] for k in ("kfold", "stratified", "holdout_random") if k in res]
    if "forward" in res and rnd:
        r, f = float(np.mean(rnd)), res["forward"]["mean"]
        if better(r, f):
            notes.append(f"Random splits give {metric} {r:.3f}. Forward-chaining (past to future) gives {f:.3f}. Random splits score too high: same-year, same-district rows sit on both sides.")
        else:
            notes.append(f"Forward-chaining ({f:.3f}) is not worse than random splits ({r:.3f}). Little leakage here.")
    tol = 0.01
    if "group_district" in res and "kfold" in res:
        g, k = res["group_district"]["mean"], res["kfold"]["mean"]
        notes.append(f"Unseen districts: {g:.3f} vs K-Fold {k:.3f}. " + ("New districts are harder." if better(k, g) and abs(k - g) > tol else "About the same, so district identity is not the leak. Time and weather overlap is."))
    if "group_year" in res and "kfold" in res:
        g, k = res["group_year"]["mean"], res["kfold"]["mean"]
        notes.append(f"Unseen years: {g:.3f} vs K-Fold {k:.3f}. " + ("Same-year rows share weather, so this is the stricter test." if better(k, g) and abs(k - g) > tol else "No big drop."))
    spread = max(res, key=lambda k: res[k]["sd"])
    notes.append(f"Most unstable: {res[spread]['label']} (fold sd {res[spread]['sd']:.3f}). One split can mislead.")
    big = max(res, key=lambda k: res[k]["gap"] if task == "clf" else -res[k]["gap"])
    notes.append(f"Biggest train–test gap: {res[big]['label']} ({abs(res[big]['gap']):.3f}). A big gap means over-fitting.")
    return notes
