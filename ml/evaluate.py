"""Evaluation helpers: threshold metrics, curves, calibration, regression diagnostics, bootstrap CIs, comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error,
                             precision_recall_curve, r2_score, roc_auc_score, roc_curve)


def clf_scores(y, p) -> dict:
    """Threshold-free metrics for a probabilistic classifier."""
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return {"ROC-AUC": None, "PR-AUC": None, "Brier": None, "base_rate": float(y.mean())}
    return {"ROC-AUC": float(roc_auc_score(y, p)), "PR-AUC": float(average_precision_score(y, p)),
            "Brier": float(brier_score_loss(y, np.clip(p, 0, 1))), "base_rate": float(y.mean())}


def confusion(y, p, thr: float) -> dict:
    """Confusion matrix and the usual rates at probability threshold `thr`."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: float(a / b) if b else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {"threshold": thr, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": div(tp + tn, len(y)),
            "precision": prec, "recall": rec, "specificity": div(tn, tn + fp), "f1": div(2 * prec * rec, prec + rec),
            "flagged_share": div(tp + fp, len(y)), "fpr": div(fp, fp + tn)}


def curves(y, p, n: int = 120) -> dict:
    """ROC, PR and calibration curve points (down-sampled so the payload stays small)."""
    y = np.asarray(y).astype(int)
    fpr, tpr, thr = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    pick = lambda a: np.unique(np.linspace(0, len(a) - 1, min(n, len(a))).astype(int))
    i, j = pick(fpr), pick(pr)
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return {"roc": {"fpr": fpr[i].round(4).tolist(), "tpr": tpr[i].round(4).tolist()},
            "pr": {"precision": pr[j].round(4).tolist(), "recall": rc[j].round(4).tolist(), "base_rate": float(y.mean())},
            "calibration": {"pred": prob_pred.round(4).tolist(), "true": prob_true.round(4).tolist()}}


def reg_scores(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return {"MAE": float(mean_absolute_error(y, yhat)), "MSE": float(mean_squared_error(y, yhat)),
            "RMSE": float(np.sqrt(mean_squared_error(y, yhat))), "R2": float(r2_score(y, yhat))}


def residuals(y, yhat, n: int = 600, seed: int = 0) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    idx = np.random.default_rng(seed).choice(len(y), min(n, len(y)), replace=False)
    r = y - yhat
    hist, edges = np.histogram(r, bins=30)
    return {"pred": yhat[idx].round(2).tolist(), "true": y[idx].round(2).tolist(),
            "hist": {"counts": hist.tolist(), "edges": edges.round(2).tolist()}}


def breakdown(df: pd.DataFrame, by: str, thr: float) -> list[dict]:
    """Per-group failure rate, flagged share, recall, precision and AUC (df has y, p columns)."""
    rows = []
    for g, d in df.groupby(by):
        if len(d) < 15:
            continue
        c = confusion(d.y, d.p, thr)
        auc = roc_auc_score(d.y, d.p) if d.y.nunique() > 1 else None
        rows.append({by: g if not isinstance(g, (np.integer,)) else int(g), "n": int(len(d)), "failure_rate": float(d.y.mean()),
                     "flagged": c["flagged_share"], "recall": c["recall"], "precision": c["precision"], "fpr": c["fpr"],
                     "roc_auc": None if auc is None else float(auc)})
    return rows


def bootstrap(y, p, fn, n: int = 300, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of metric `fn(y, p)` over resampled district-years."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compare(y, pa, pb, thr: float = 0.2, n: int = 300, seed: int = 0) -> dict:
    """Paired bootstrap CI of ROC-AUC / PR-AUC differences (B - A) and McNemar test at threshold `thr`."""
    from scipy.stats import chi2
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    d = {"roc": [], "pr": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d["roc"].append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
        d["pr"].append(average_precision_score(y[i], pb[i]) - average_precision_score(y[i], pa[i]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    a, b = pa >= thr, pb >= thr
    n01, n10 = int(((~a) & b & ((y == 1) == b)).sum()), int((a & (~b) & ((y == 1) == a)).sum())  # B-only / A-only correct
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
    return {"roc_auc_diff_ci": ci(d["roc"]), "pr_auc_diff_ci": ci(d["pr"]),
            "roc_significant": not (ci(d["roc"])[0] <= 0 <= ci(d["roc"])[1]), "pr_significant": not (ci(d["pr"])[0] <= 0 <= ci(d["pr"])[1]),
            "mcnemar": {"b_only_correct": n01, "a_only_correct": n10, "chi2": float(stat), "p_value": float(1 - chi2.cdf(stat, 1))}}


def best_threshold(y, p, cost_ratio: float) -> dict:
    """Threshold minimising expected cost where a missed failure costs `cost_ratio` x a false alarm."""
    y, p = np.asarray(y).astype(int), np.asarray(p)
    best = None
    for thr in np.unique(np.round(np.linspace(0.02, 0.9, 89), 3)):
        c = confusion(y, p, float(thr))
        cost = c["fn"] * cost_ratio + c["fp"]
        if best is None or cost < best[0]:
            best = (cost, c)
    return {**best[1], "cost": float(best[0])}
