"""Step 8: live forecast for 2016-2026 kharif seasons, scored on official yields where they exist.

* Weather: IMD yearly archive 2016-2025 + IMD real-time 2026 (1 Jun - 31 Oct), same district extraction as step 2.
* Features: identical stage-stress features; SPEI uses the same 1990-2004 reference distribution as training.
* Model: 'LIVE' feature set = mid-season stress + SPEI + irrigated share + zone (no last-year anomaly, because recent
  district yields are not available). Its accuracy is measured with the same forward-chaining test (2005-2015).
* Recent years: with DES APY yields (step 1b) each year 2016-2022 is predicted by a model trained on 1990..t-1 and
  scored (outputs/table_recent_validation.csv, table_recent_by_year.csv); the final model is trained on 1990-2022
  and forecasts 2023-2026.
* Outputs: outputs/forecast_2016_2026.csv, outputs/table_live_validation.csv, outputs/table_forecast_by_year.csv,
  outputs/fig_risk_map_2026.png
"""
import importlib.util
import json
from pathlib import Path

import imdlib as imd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, OUT = ROOT / "data/raw", ROOT / "data/processed", ROOT / "outputs"


def mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


W, FE, M, EX = mod("02_district_weather"), mod("03_features"), mod("05_models"), mod("06_explain")


def district_series(da, matched, buffer):
    arr = da.values.astype("float32")
    arr[(arr < -90) | (arr > 900)] = np.nan
    lats, lons = da.lat.values, da.lon.values
    valid = np.isfinite(arr).mean(axis=0) > 0.5
    out = np.full((len(matched), arr.shape[0]), np.nan, dtype="float32")
    for k, m in enumerate(matched):
        ii, jj = zip(*W.grid_index(m[6], lats, lons, valid, buffer))
        out[k] = np.nanmean(arr[:, list(ii), list(jj)], axis=1)
    return out, pd.to_datetime(da.time.values)


def recent_weather(matched):
    series = {}
    for var, buf in (("rain", 0.0), ("tmax", 0.5), ("tmin", 0.5)):
        arch = imd.open_data(var, 2016, 2025, fn_format="yearwise", file_dir=str(RAW / "imd")).get_xarray()[var]
        rt = imd.open_real_data(var, "2026-06-01", "2026-10-31", file_dir=str(RAW / "imd_rt")).get_xarray()[var]
        a, da = district_series(arch, matched, buf)
        b, db = district_series(rt, matched, buf)
        series[var] = np.concatenate([a, b], axis=1); dates = da.append(db)
    return series, dates


def stage_features(series, dates, codes, lat):
    rows = []
    doy = dates.dayofyear.values
    for k, code in enumerate(codes):
        r_, tx_, tn_ = series["rain"][k], series["tmax"][k], series["tmin"][k]
        pet = FE.hargreaves_pet(tx_, tn_, float(lat[k]), doy)
        for yr in sorted(set(dates.year)):
            rec = {"dist_code": int(code), "year": yr}
            for st, ((m0, d0), (m1, d1)) in FE.STAGES.items():
                sel = (dates >= pd.Timestamp(yr, m0, d0)) & (dates <= pd.Timestamp(yr, m1, d1))
                r, tx, tn, pe = r_[sel], tx_[sel], tn_[sel], pet[sel]
                rec.update({f"{st}_rain": np.nansum(r), f"{st}_rainy_days": int((r >= 2.5).sum()),
                            f"{st}_heavy_rain_days": int((r >= 64.5).sum()), f"{st}_dry_spell": FE.longest_run(r < 2.5),
                            f"{st}_tmax": np.nanmean(tx), f"{st}_tmin": np.nanmean(tn),
                            f"{st}_heat_days": int((tx >= 35).sum()), f"{st}_warm_nights": int((tn >= 25).sum()),
                            f"{st}_gdd": np.nansum(np.clip((tx + tn) / 2 - 10, 0, None)), f"{st}_wbal": np.nansum(r - pe)})
            season = (dates >= pd.Timestamp(yr, 6, 1)) & (dates <= pd.Timestamp(yr, 10, 31))
            rec["season_wbal"] = np.nansum(r_[season] - pet[season])
            rows.append(rec)
    f = pd.DataFrame(rows)
    f["cum_mid_wbal"] = f.pre_wbal + f.early_wbal + f.mid_wbal
    return f


def add_spei(new, hist):
    """Apply the SAME log-logistic fitted on 1990-2004 (training reference) to the new years."""
    ref = hist[hist.year.between(*FE.REF_YEARS)]
    for col in ["pre_wbal", "early_wbal", "mid_wbal", "late_wbal", "cum_mid_wbal", "season_wbal"]:
        out = col.replace("_wbal", "_spei"); new[out] = np.nan
        for code, g in new.groupby("dist_code"):
            r = ref.loc[ref.dist_code == code, col].dropna()
            if len(r) < 8: continue
            try:
                c, loc, scale = stats.fisk.fit(r, loc=r.min() - 1e-3 - 0.1 * r.std())
                p = stats.fisk.cdf(g[col], c, loc=loc, scale=scale)
            except Exception:
                p = stats.norm.cdf((g[col] - r.mean()) / r.std())
            new.loc[g.index, out] = stats.norm.ppf(np.clip(p, 0.001, 0.999))
    return new


def draw_map(ax, polys_by_code, values, colors_of):
    for code, geom in polys_by_code.items():
        col = colors_of(values.get(code))
        for g in getattr(geom, "geoms", [geom]):
            verts = list(g.exterior.coords); codes_ = [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 2) + [MPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MPath(verts, codes_), facecolor=col, edgecolor="white", lw=0.15))


def main():
    d = M.load(); fs = M.feature_sets(d.columns)
    live = [c for c in fs["MID"] if c != "lag_anom"]
    test = d.year.isin(M.TEST_YEARS); tune_d = d[d.year <= 2004]
    pos_w = float((tune_d.failure == 0).sum() / (tune_d.failure == 1).sum())
    _, params = M.clf_models(pos_w)["XGBoost"]
    base = M.clf_models(1.0)["XGBoost"][0]          # calibrated (no class re-weighting); tuned on years <= 2004
    _, p, yv, pv = M.tune(base, params, tune_d, live, "failure")
    model = clone(base).set_params(**p)
    pr = M.outer(model, d, live, "failure")
    amber, red = EX.AMBER, EX.RED
    yt = d.failure[test]; pt = pr[test]
    lv = pd.Series(np.where(pt >= red, "Red", np.where(pt >= amber, "Amber", "Green")), index=yt.index)
    val = {"ROC-AUC": roc_auc_score(yt, pt), "PR-AUC": average_precision_score(yt, pt), "base_rate": yt.mean(),
           "red_failure_rate": yt[lv == "Red"].mean(), "green_failure_rate": yt[lv == "Green"].mean(),
           "red_amber_recall": yt[lv != "Green"].sum() / yt.sum(), "amber": amber, "red": red}
    pd.Series(val).round(3).to_csv(OUT / "table_live_validation.csv", header=["value"])
    print("live model validation 2005-2015:", {k: round(v, 3) for k, v in val.items()})

    # ---- recent weather -> features ----
    yt_tab = pd.read_csv(PROC / "rice_yield.csv")
    dists = yt_tab[["dist_code", "state", "district"]].drop_duplicates("dist_code")
    matched = [x for x in W.match(dists, W.load_polygons()) if x[3] is not None]
    series, dates = recent_weather(matched)
    codes = np.array([x[0] for x in matched]); lat = np.array([x[6].centroid.y for x in matched])
    new = add_spei(stage_features(series, dates, codes, lat), pd.read_csv(PROC / "features.csv"))
    irr = yt_tab.sort_values("year").groupby("dist_code").irrig_share.last().rename("irrig_lag")
    z = pd.read_csv(PROC / "zones.csv")[["dist_code", "zone"]]
    new = new.merge(irr, on="dist_code", how="left").merge(z, on="dist_code", how="left")
    for k in sorted(d.zone.dropna().unique()):
        new[f"zone_{int(k)}"] = (new.zone == k).astype(int)

    new.to_csv(PROC / "features_recent.csv", index=False)      # 2016-2026 stage features (reused by step 9 / experiments)
    # ---- recent official yields (DES APY 2016-2022, step 1b) -> score recent years, retrain on everything ----
    new = new.reset_index(drop=True)
    ext = PROC / "rice_yield_extended.csv"
    if ext.exists():
        lab = pd.read_csv(ext)
        lab = lab[(lab.year >= 2016) & lab.anomaly_pct.notna()][["dist_code", "year", "anomaly_pct", "failure"]]
        new = new.merge(lab, on=["dist_code", "year"], how="left")
    else:
        new["anomaly_pct"], new["failure"] = np.nan, np.nan
    hist_tr = d[["dist_code", "year"] + live + ["failure"]]
    lab_new = new[new.failure.notna()]
    new["p_failure"], new["model"] = np.nan, ""
    for t in sorted(lab_new.year.unique()):          # forward-chaining: year t predicted from years < t only
        tr = pd.concat([hist_tr, lab_new.loc[lab_new.year < t, hist_tr.columns]])
        mdl = clone(base).set_params(**p).fit(tr[live], tr.failure.astype(int))
        idx = new.index[new.year == t]
        new.loc[idx, "p_failure"] = mdl.predict_proba(new.loc[idx, live])[:, 1]
        new.loc[idx, "model"] = f"trained 1990-{t - 1}"
    tr = pd.concat([hist_tr, lab_new[hist_tr.columns]])
    last = int(tr.year.max())
    final = clone(base).set_params(**p).fit(tr[live], tr.failure.astype(int))
    fut = new.p_failure.isna()
    new.loc[fut, "p_failure"] = final.predict_proba(new.loc[fut, live])[:, 1]
    new.loc[fut, "model"] = f"trained 1990-{last}"
    print(f"final model trained on {len(tr)} district-seasons 1990-{last}")
    new["risk"] = np.where(new.p_failure >= red, "Red", np.where(new.p_failure >= amber, "Amber", "Green"))
    sh = final.get_booster().predict(xgb.DMatrix(new[live]), pred_contribs=True)[:, :-1]
    reasons = []
    for i in range(len(new)):
        s = pd.Series(sh[i], index=live)
        s = s[[c for c in live if not c.startswith("zone_")]].sort_values(ascending=False)
        reasons.append("; ".join(f"{EX.nice(c)} = {new.iloc[i][c]:.1f}" for c in s.index[:3] if s[c] > 0))
    new["top_reasons"] = reasons

    # ---- score the recent years against official yields ----
    sc = new[new.failure.notna()].copy(); sc["failure"] = sc.failure.astype(int)
    if len(sc):
        lv2 = sc.risk
        rv = {"years": f"{int(sc.year.min())}-{int(sc.year.max())}", "district_seasons": len(sc),
              "ROC-AUC": roc_auc_score(sc.failure, sc.p_failure), "PR-AUC": average_precision_score(sc.failure, sc.p_failure),
              "base_rate": sc.failure.mean(), "red_failure_rate": sc.failure[lv2 == "Red"].mean(),
              "amber_failure_rate": sc.failure[lv2 == "Amber"].mean(), "green_failure_rate": sc.failure[lv2 == "Green"].mean(),
              "red_amber_recall": sc.failure[lv2 != "Green"].sum() / max(1, sc.failure.sum()),
              "flagged_share": (lv2 != "Green").mean(), "n_red": int((lv2 == "Red").sum()), "n_amber": int((lv2 == "Amber").sum()),
              "n_green": int((lv2 == "Green").sum()), "last_labelled_year": last}
        pd.Series(rv).to_csv(OUT / "table_recent_validation.csv", header=["value"])
        ry = sc.groupby("year").apply(lambda g: pd.Series({
            "actual_failure_rate": g.failure.mean(), "flagged_red_or_amber": (g.risk != "Green").mean(),
            "recall_red_or_amber": g.failure[g.risk != "Green"].sum() / max(1, g.failure.sum()),
            "red_failure_rate": g.failure[g.risk == "Red"].mean() if (g.risk == "Red").any() else np.nan,
            "n": len(g)}), include_groups=False)
        ry.round(3).to_csv(OUT / "table_recent_by_year.csv")
        print("recent-year validation (official DES yields):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rv.items()})
        print(ry.round(3).to_string())
    new = new.merge(dists, on="dist_code")
    new = new.rename(columns={"anomaly_pct": "actual_anomaly_pct", "failure": "actual_failure"})
    keep = ["year", "state", "district", "risk", "p_failure", "top_reasons", "mid_heat_days", "mid_dry_spell", "cum_mid_spei",
            "actual_anomaly_pct", "actual_failure", "model"]
    new.sort_values(["year", "p_failure"], ascending=[True, False])[keep].round(3).to_csv(OUT / "forecast_2016_2026.csv", index=False)
    new["season_rain"] = new[["pre_rain", "early_rain", "mid_rain", "late_rain"]].sum(axis=1)
    hist = pd.read_csv(PROC / "features.csv"); hist = hist[hist.year.between(1990, 2015)]
    normal = hist[["pre_rain", "early_rain", "mid_rain", "late_rain"]].sum(axis=1).groupby(hist.dist_code).mean()
    new["rain_departure"] = 100 * (new.season_rain / new.dist_code.map(normal) - 1)
    by = new.groupby("year").agg(red=("risk", lambda s: (s == "Red").mean()), amber=("risk", lambda s: (s == "Amber").mean()),
                                 mean_p_failure=("p_failure", "mean"), median_rain_departure_pct=("rain_departure", "median"))
    by.round(3).to_csv(OUT / "table_forecast_by_year.csv")
    print(by.round(3).to_string())

    # ---- 2026 risk map ----
    polys = {x[0]: x[6] for x in matched}
    v26 = new[new.year == 2026].set_index("dist_code").risk.to_dict()
    pal = {"Red": "#b23a2e", "Amber": "#e0a030", "Green": "#5c9a62", None: "#e6e6e6"}
    fig, ax = plt.subplots(figsize=(5.6, 6.0), dpi=170)
    for f in W.load_polygons():   # light background of all districts
        for g in getattr(f["geom"], "geoms", [f["geom"]]):
            verts = list(g.exterior.coords)
            ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 2) + [MPath.CLOSEPOLY]),
                                   facecolor="#f2f2f2", edgecolor="white", lw=0.1))
    draw_map(ax, polys, v26, lambda r: pal.get(r, "#e6e6e6"))
    ax.set_xlim(68, 98); ax.set_ylim(6.5, 37.5); ax.set_aspect("equal"); ax.axis("off")
    cnt = pd.Series(v26).value_counts()
    for i, k in enumerate(["Red", "Amber", "Green"]):
        ax.scatter([], [], s=40, color=pal[k], label=f"{k}: {cnt.get(k, 0)} districts")
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    ax.set_title("Kharif 2026 rice crop-failure risk (IMD weather to 15 Sep 2026)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_risk_map_2026.png"); plt.close(fig)
    json.dump({"live_validation": val}, open(OUT / "live_summary.json", "w"), default=float)


if __name__ == "__main__":
    main()
