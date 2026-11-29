"""Step 4 (Unit 6): agro-climatic zoning of districts from climate normals and irrigation, never from yield.

Normals use 1990-2004 only (before every test year). Compares K-means (k by silhouette), hierarchical (Ward)
and DBSCAN; PCA for visualisation.
Output: data/processed/zones.csv, outputs/fig_zones_pca.png, outputs/zones_summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    f = pd.read_csv(PROC / "features.csv")
    y = pd.read_csv(PROC / "rice_yield.csv")
    f = f[f.year.between(1990, 2004)].copy()
    f["season_rain"] = f[["pre_rain", "early_rain", "mid_rain", "late_rain"]].sum(axis=1)
    g = f.groupby("dist_code")
    norms = pd.DataFrame({
        "season_rain": g.season_rain.mean(),
        "rain_cv": g.season_rain.std() / g.season_rain.mean(),
        "mid_tmax": g.mid_tmax.mean(),
        "season_tmin": g[["early_tmin", "mid_tmin", "late_tmin"]].mean().mean(axis=1),
        "mid_heat_days": g.mid_heat_days.mean(),
        "season_wbal": g.season_wbal.mean(),
    })
    irr = y[y.year <= 2004].groupby("dist_code").irrig_share.mean()
    norms["irrig_share"] = irr
    norms = norms.dropna()
    X = StandardScaler().fit_transform(norms)

    rows = []
    for k in range(3, 9):
        km = KMeans(k, n_init=20, random_state=42).fit(X)
        hc = AgglomerativeClustering(k, linkage="ward").fit(X)
        rows.append({"k": k, "kmeans_silhouette": silhouette_score(X, km.labels_),
                     "ward_silhouette": silhouette_score(X, hc.labels_)})
    sel = pd.DataFrame(rows)
    best_k = int(sel.loc[sel.kmeans_silhouette.idxmax(), "k"])
    km = KMeans(best_k, n_init=20, random_state=42).fit(X)

    # DBSCAN: eps from the knee of the 4-NN distance curve (approximated by its 90th percentile)
    d4 = np.sort(NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)[0][:, -1])
    eps = float(np.quantile(d4, 0.90))
    db = DBSCAN(eps=eps, min_samples=5).fit(X)
    n_db = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    sel.to_csv(OUT / "zones_model_selection.csv", index=False)

    norms["zone"] = km.labels_ + 1
    norms.reset_index().to_csv(PROC / "zones.csv", index=False)
    summ = norms.groupby("zone").agg(districts=("season_rain", "size"), season_rain_mm=("season_rain", "mean"),
                                     rain_cv=("rain_cv", "mean"), mid_tmax=("mid_tmax", "mean"),
                                     mid_heat_days=("mid_heat_days", "mean"), irrig_share=("irrig_share", "mean")).round(2)
    summ.to_csv(OUT / "zones_summary.csv")

    pca = PCA(2).fit(X); P = pca.transform(X)
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    cmap = plt.get_cmap("tab10")
    for z in sorted(norms.zone.unique()):
        m = norms.zone.values == z
        ax.scatter(P[m, 0], P[m, 1], s=14, color=cmap(z - 1), label=f"Zone {z} (n={m.sum()})", alpha=.85, linewidths=0)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}% variance)")
    ax.set_title("Agro-climatic zones of rice districts (K-means on climate + irrigation)", fontsize=9)
    ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_zones_pca.png"); plt.close(fig)

    print(sel.round(3).to_string(index=False))
    print(f"chosen K-means k={best_k}; DBSCAN (eps={eps:.2f}) found {n_db} clusters, "
          f"noise {100*(db.labels_==-1).mean():.0f}%")
    print(summ.to_string())


if __name__ == "__main__":
    main()
