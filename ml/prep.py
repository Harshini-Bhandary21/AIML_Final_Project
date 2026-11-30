"""Pre-processing lab (rubric D): cleaning toggles with before/after effects, PCA, clustering and model-based imputation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from . import config as C
from . import data as D

REASONS = {
    "labelled_only": "Rows without a published yield have no label (2023-2026 are forecasts, and some districts have gaps), so they cannot be used to train or score.",
    "drop_sparse": "A feature with a large share of missing values carries little information and makes imputation unreliable.",
    "impute": "Most scikit-learn models cannot read NaN. Median keeps the middle of a skewed distribution; KNN borrows from similar district-seasons; "
              "the iterative imputer predicts each missing value from the other columns (an ML model).",
    "winsorise": "Capping the extreme 1% on each side limits the pull of a few freak values on distance- and gradient-based models (trees do not need it).",
    "scale": "Distance and gradient based models (KNN, SVM, polynomial/logistic regression) need features on comparable scales; trees ignore scaling.",
}


def _base() -> pd.DataFrame:
    return D.labelled(D.panel()).query("year <= @C.LAST_LABEL_YEAR")


def preview(steps: dict) -> dict:
    """Apply the toggled steps to the labelled rows; report counts and distribution shift for the chosen variable."""
    P = D.panel()
    feats = D.default_features()
    df = P[feats + ["failure", "year"]].copy()
    log = [{"step": "raw panel (1990-2026)", "rows": len(df), "missing_cells": int(df[feats].isna().sum().sum()), "reason": "Starting point"}]
    if steps.get("labelled_only", True):
        df = df[df.failure.notna()]
        log.append({"step": "keep rows with a label", "rows": len(df), "missing_cells": int(df[feats].isna().sum().sum()), "reason": REASONS["labelled_only"]})
    cols = list(feats)
    thr = steps.get("sparse_threshold", 0.4)
    if steps.get("drop_sparse", True):
        drop = [c for c in cols if df[c].isna().mean() > thr]
        cols = [c for c in cols if c not in drop]
        log.append({"step": f"drop features with >{int(thr * 100)}% missing", "rows": len(df), "features": len(cols), "dropped": drop,
                    "missing_cells": int(df[cols].isna().sum().sum()), "reason": REASONS["drop_sparse"]})
    var = steps.get("variable") if steps.get("variable") in cols else cols[0]
    before = df[var].dropna()
    imp_rmse = None
    method = steps.get("impute", "median")
    X = df[cols].copy()
    if method != "none":
        imp = {"median": SimpleImputer(strategy="median"), "knn": KNNImputer(n_neighbors=5),
               "iterative": IterativeImputer(max_iter=5, random_state=0, sample_posterior=False)}[method]
        # honest quality check: hide 5% of known values, impute, compare with the truth
        sub = X.sample(min(2000, len(X)), random_state=0)
        rng = np.random.default_rng(0)
        mask = (rng.random(sub.shape) < 0.05) & sub.notna().values
        masked = sub.mask(mask)
        rec = pd.DataFrame(imp.fit_transform(masked), columns=cols, index=sub.index)
        sd = sub.std().replace(0, np.nan).values
        imp_rmse = float(np.nanmean(np.sqrt(np.nanmean(((rec.values - sub.values) / sd) ** 2 * mask, axis=0) / np.maximum(mask.mean(0), 1e-9))))
        X = pd.DataFrame(imp.fit_transform(X), columns=cols, index=X.index)
        log.append({"step": f"impute missing values ({method})", "rows": len(X), "missing_cells": 0, "reason": REASONS["impute"],
                    "masked_rmse_std_units": imp_rmse})
    if steps.get("winsorise", False) and method != "none":
        lo, hi = X.quantile(0.01), X.quantile(0.99)
        n_cap = int(((X < lo) | (X > hi)).sum().sum())
        X = X.clip(lo, hi, axis=1)
        log.append({"step": "winsorise 1%/99%", "rows": len(X), "values_capped": n_cap, "reason": REASONS["winsorise"]})
    scaler = steps.get("scale", "none")
    if scaler != "none" and method != "none":
        X = pd.DataFrame((StandardScaler() if scaler == "standard" else RobustScaler()).fit_transform(X), columns=cols, index=X.index)
        log.append({"step": f"scale ({scaler})", "rows": len(X), "reason": REASONS["scale"]})
    after = X[var].dropna() if var in X else before
    h = lambda s, edges: np.histogram(s, edges)[0].tolist()
    edges = np.linspace(min(before.min(), after.min()), max(before.max(), after.max()), 26)
    return {"log": log, "variable": var, "hist": {"edges": edges.round(3).tolist(), "before": h(before, edges), "after": h(after, edges)},
            "summary_before": {"mean": float(before.mean()), "std": float(before.std())}, "summary_after": {"mean": float(after.mean()), "std": float(after.std())},
            "final_rows": len(X), "final_features": len(cols)}


def pca(features: list[str] | None = None, color: str = "failure") -> dict:
    df = _base()
    cols = features or [c for c in D.feature_groups()["mid_stage"] + D.feature_groups()["pre_stage"] + D.feature_groups()["early_stage"]]
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[cols]))
    p = PCA(n_components=min(10, len(cols))).fit(X)
    Z = p.transform(X)
    idx = np.random.default_rng(0).choice(len(df), min(1500, len(df)), replace=False)
    load = pd.DataFrame(p.components_[:3].T, index=cols, columns=["PC1", "PC2", "PC3"])
    top = {pc: [{"feature": f, "loading": float(v)} for f, v in load[pc].reindex(load[pc].abs().sort_values(ascending=False).index).head(6).items()] for pc in load}
    cum = np.cumsum(p.explained_variance_ratio_)
    return {"n_features": len(cols), "explained": p.explained_variance_ratio_.round(4).tolist(), "cumulative": cum.round(4).tolist(),
            "components_for_90pct": int(np.searchsorted(cum, 0.9) + 1), "loadings": top,
            "points": {"x": Z[idx, 0].round(3).tolist(), "y": Z[idx, 1].round(3).tolist(), "color": df[color].iloc[idx].astype(int).tolist()}}


def district_profile() -> pd.DataFrame:
    """Climate profile per district from 1990-2004 only (no yield used), like the original agro-climatic zones."""
    P = D.panel()
    r = P[P.year.between(*C.REF_YEARS)].copy()
    r["season_rain"] = r[["pre_rain", "early_rain", "mid_rain", "late_rain"]].sum(axis=1)
    g = r.groupby("dist_code")
    prof = pd.DataFrame({"season_rain": g.season_rain.mean(), "rain_cv": g.season_rain.std() / g.season_rain.mean(), "mid_tmax": g.mid_tmax.mean(),
                         "season_tmin": g[["pre_tmin", "early_tmin", "mid_tmin", "late_tmin"]].mean().mean(axis=1), "mid_heat_days": g.mid_heat_days.mean(),
                         "season_wbal": g.season_wbal.mean(), "irrigated_share": g.irrig_lag.mean()})
    return prof.dropna()


def cluster(k: int = 3, method: str = "kmeans", eps: float = 1.0, min_samples: int = 5) -> dict:
    prof = district_profile()
    X = StandardScaler().fit_transform(prof)
    ks = list(range(2, 9))
    elbow = []
    for kk in ks:
        km = KMeans(kk, n_init=10, random_state=0).fit(X)
        elbow.append({"k": kk, "inertia": float(km.inertia_), "silhouette": float(silhouette_score(X, km.labels_)),
                      "ward_silhouette": float(silhouette_score(X, AgglomerativeClustering(kk, linkage="ward").fit_predict(X)))})
    if method == "kmeans":
        lab = KMeans(k, n_init=20, random_state=0).fit_predict(X)
    elif method == "ward":
        lab = AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    else:
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    prof = prof.assign(cluster=lab)
    prof["state"] = prof.index.map(D.district_table().set_index("dist_code").state)
    Z = PCA(2).fit_transform(X)
    valid = lab != -1
    sil = float(silhouette_score(X[valid], lab[valid])) if valid.sum() > 5 and len(set(lab[valid])) > 1 else None
    return {"method": method, "k": int(len(set(lab)) - (1 if -1 in lab else 0)), "silhouette": sil, "noise_points": int((lab == -1).sum()), "elbow": elbow,
            "profiles": prof.groupby("cluster").mean(numeric_only=True).round(2).reset_index().to_dict("records"),
            "sizes": {int(c): int((lab == c).sum()) for c in sorted(set(lab))},
            "points": {"x": Z[:, 0].round(3).tolist(), "y": Z[:, 1].round(3).tolist(), "cluster": lab.tolist()},
            "labels": {int(c): int(l) for c, l in zip(prof.index, lab)}}
