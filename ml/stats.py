"""Descriptive statistics (rubric B) with rule-based inference sentences generated from the live numbers."""
from __future__ import annotations

import pandas as pd
from scipy import stats as sps

from . import data as D

MEASURES = ["count", "missing_pct", "mean", "median", "mode", "std", "variance", "min", "q1", "q3", "iqr", "max", "range", "cv_pct", "skew",
            "kurtosis", "outliers_iqr"]


def describe_series(s: pd.Series) -> dict:
    x = s.dropna().astype(float)
    if x.empty:
        return {m: None for m in MEASURES} | {"count": 0, "missing_pct": 100.0}
    q1, q3 = x.quantile([.25, .75])
    iqr = q3 - q1
    mode = x.round(2).mode()
    out = {"count": int(len(x)), "missing_pct": float(s.isna().mean() * 100), "mean": float(x.mean()), "median": float(x.median()),
           "mode": float(mode.iloc[0]) if len(mode) else None, "std": float(x.std()), "variance": float(x.var()), "min": float(x.min()),
           "q1": float(q1), "q3": float(q3), "iqr": float(iqr), "max": float(x.max()), "range": float(x.max() - x.min()),
           "cv_pct": float(x.std() / abs(x.mean()) * 100) if x.mean() else None, "skew": float(sps.skew(x)), "kurtosis": float(sps.kurtosis(x)),
           "outliers_iqr": int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())}
    return out


def group_key(df: pd.DataFrame, group: str) -> pd.Series | None:
    if group in (None, "", "none"):
        return None
    if group == "decade":
        return (df.year // 10 * 10).astype(str) + "s"
    if group == "irrigation":
        return pd.cut(df.irrig_lag, [-0.01, 0.3, 0.6, 1.01], labels=["rainfed (<30%)", "partial (30-60%)", "irrigated (>60%)"]).astype(str)
    if group == "failure":
        return df.failure.map({0: "normal", 1: "failure"})
    return df[group].astype(str)


def infer(variable: str, overall: dict, groups: dict[str, dict] | None) -> list[str]:
    """Short plain-English readings of the numbers (simple rules, no LLM)."""
    out = []
    sk = overall["skew"]
    if sk is not None:
        shape = "balanced" if abs(sk) < 0.5 else ("skewed right (a few very high values)" if sk > 0 else "skewed left (a few very low values)")
        out.append(f"{variable} is {shape}. Mean {overall['mean']:.2f}, median {overall['median']:.2f}." + (" Prefer the median." if abs(sk) >= 0.5 else ""))
    if overall["cv_pct"] is not None:
        lvl = "low" if overall["cv_pct"] < 30 else "medium" if overall["cv_pct"] < 80 else "very high"
        out.append(f"Spread is {lvl} (CV {overall['cv_pct']:.0f}%).")
    if overall["outliers_iqr"]:
        out.append(f"{overall['outliers_iqr']} extreme values ({overall['outliers_iqr'] / overall['count'] * 100:.1f}%). Kept: they are real weather.")
    if overall["missing_pct"] > 5:
        out.append(f"{overall['missing_pct']:.0f}% missing. Needs filling for most models.")
    if groups and len(groups) > 1:
        means = {g: v["mean"] for g, v in groups.items() if v["mean"] is not None and v["count"] >= 20}
        if len(means) > 1:
            hi, lo = max(means, key=means.get), min(means, key=means.get)
            out.append(f"Highest group: {hi} ({means[hi]:.2f}). Lowest: {lo} ({means[lo]:.2f}).")
    if variable == "failure":
        out.append(f"Only {overall['mean'] * 100:.1f}% of seasons failed. “Always normal” is already about {100 - overall['mean'] * 100:.0f}% accurate, so accuracy misleads. Use PR-AUC and recall.")
    return out


def describe(variables: list[str], group: str, df: pd.DataFrame | None = None) -> dict:
    P = D.panel() if df is None else df
    gk = group_key(P, group)
    res = {}
    for v in variables:
        overall = describe_series(P[v])
        groups = None
        if gk is not None:
            groups = {str(g): describe_series(P.loc[gk == g, v]) for g in sorted(gk.dropna().unique())}
        res[v] = {"overall": overall, "groups": groups, "inference": infer(v, overall, groups)}
    return {"measures": MEASURES, "variables": res}
