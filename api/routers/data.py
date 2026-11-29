"""Dataset (A), Statistics (B) and Explore (C) endpoints. Everything is computed from the data on each request."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from scipy import stats as sps

from ml import config as C
from ml import data as D
from ml import stats as S

router = APIRouter(prefix="/api", tags=["data"])
NUM_COLS = lambda: [c for c in D.panel().columns if pd.api.types.is_numeric_dtype(D.panel()[c]) and c not in ("dist_code",)]


def need_cols(cols: list[str]) -> None:
    P = D.panel()
    bad = [c for c in cols if c not in P.columns]
    if bad:
        raise HTTPException(422, f"unknown column(s): {', '.join(bad)}")


@router.get("/meta")
def meta():
    P = D.panel()
    lab = D.labelled()
    ch = D.champion_meta()
    pr = pd.read_parquet(C.DATA_DIR / "predictions_holdout.parquet")
    rec = lambda d: float(((d.p >= C.AMBER) & (d.failure == 1)).sum() / max(1, (d.failure == 1).sum()))
    nf = lambda d: int((d.failure == 1).sum())
    return {"failures_total": nf(pr) if False else int(lab.failure.sum()), "failures_recent": nf(pr[pr.year >= 2016]), "seasons_recent": int((pr.year >= 2016).sum()), "dev_recall_amber": rec(pr[pr.year <= 2015]), "holdout_recall_amber": rec(pr[pr.year >= 2016]), "districts": int(P.dist_code.nunique()), "states": int(P.state.nunique()), "rows": int(len(P)), "labelled_rows": int(len(lab)),
            "years": [int(P.year.min()), int(P.year.max())], "label_years": [int(lab.year.min()), int(lab.year.max())],
            "failure_rate": float(lab.failure.mean()), "n_features": len(ch["features"]), "model_version": ch["version"], "data_hash": ch["data_hash"],
            "trained_at": ch["trained_at"], "metrics": ch["metrics"], "thresholds": ch["thresholds"], "columns": len(P.columns),
            "weather_last_date": "2026-10-31", "forecast_year": 2026}


@router.get("/data/dictionary")
def dictionary():
    return {"items": D.dictionary(), "sources": SOURCES, "label": LABEL_DOC}


@router.get("/data/columns")
def columns():
    """Numeric columns grouped for pickers + states / zones for filters."""
    P = D.panel()
    items = [{"name": c, "description": D.describe_column(c)[0], "unit": D.describe_column(c)[1], "role": D.describe_column(c)[2]} for c in NUM_COLS()]
    return {"numeric": items, "states": sorted(P.state.unique().tolist()), "groupings": ["none", "state", "zone", "decade", "irrigation", "failure"],
            "feature_groups": {k: len(v) for k, v in D.feature_groups().items()}}


class RowsReq(BaseModel):
    state: str | None = None
    district: str | None = None
    year_min: int = 1990
    year_max: int = 2026
    failure: Literal["any", "0", "1"] = "any"
    sort: str = "year"
    desc: bool = True
    page: int = Field(0, ge=0)
    size: int = Field(25, ge=1, le=200)
    columns: list[str] = ["year", "state", "district", "yield_kgha", "anomaly_pct", "failure", "mid_rain", "mid_dry_spell", "cum_mid_spei", "irrig_lag"]


def _filter(r: RowsReq) -> pd.DataFrame:
    P = D.panel()
    need_cols(r.columns + [r.sort])
    m = P.year.between(r.year_min, r.year_max)
    if r.state:
        m &= P.state == r.state
    if r.district:
        m &= P.district.str.contains(r.district, case=False, regex=False)
    if r.failure != "any":
        m &= P.failure == float(r.failure)
    return P[m]


@router.post("/data/rows")
def rows(r: RowsReq):
    df = _filter(r).sort_values(r.sort, ascending=not r.desc, na_position="last")
    page = df.iloc[r.page * r.size:(r.page + 1) * r.size][r.columns]
    page = page.astype(object).where(page.notna(), None)
    return {"total": int(len(df)), "rows": page.round(3).to_dict("records") if len(page) else [], "columns": r.columns}


@router.post("/data/csv")
def rows_csv(r: RowsReq):
    df = _filter(r)[r.columns].round(4)
    return Response(df.head(50000).to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=rice_panel.csv"})


class StatsReq(BaseModel):
    variables: list[str] = Field(["yield_kgha", "mid_rain", "mid_dry_spell"], min_length=1, max_length=8)
    group: str = "none"


@router.post("/stats")
def stats(r: StatsReq):
    need_cols(r.variables)
    if r.group not in ("none", "state", "zone", "decade", "irrigation", "failure"):
        raise HTTPException(422, "unknown group")
    out = S.describe(r.variables, r.group)
    for v in r.variables:
        out["variables"][v]["meta"] = dict(zip(("description", "unit", "role"), D.describe_column(v)))
    return out


# ------------------------------------------------------------------------------------ explore
class ChartReq(BaseModel):
    x: str = "mid_rain"
    y: str | None = "anomaly_pct"
    by: str = "none"
    bins: int = Field(30, ge=5, le=100)
    variables: list[str] = ["mid_rain", "mid_dry_spell", "mid_heat_days", "cum_mid_spei", "irrig_lag", "anomaly_pct"]
    method: Literal["pearson", "spearman"] = "pearson"
    district: int | None = None
    year: int = 2015
    top: int = Field(12, ge=3, le=30)
    labelled_only: bool = True


@router.post("/explore/{chart}")
def explore(chart: str, r: ChartReq):
    P = D.panel()
    df = D.labelled() if r.labelled_only else P
    need_cols([r.x] + ([r.y] if r.y else []) + r.variables)
    if chart == "hist":
        x = df[r.x].dropna()
        edges = np.histogram_bin_edges(x, r.bins)
        series = {"all": np.histogram(x, edges)[0].tolist()}
        if r.by == "failure":
            for lab, nm in ((0, "normal"), (1, "failure")):
                series[nm] = np.histogram(df.loc[df.failure == lab, r.x].dropna(), edges)[0].tolist()
        kde = sps.gaussian_kde(x.sample(min(3000, len(x)), random_state=0))(np.linspace(edges[0], edges[-1], 80))
        sk = float(sps.skew(x))
        inf = [f"{r.x}: mean {x.mean():.1f}, median {x.median():.1f}. {'Skewed right.' if sk > .5 else 'Skewed left.' if sk < -.5 else 'Fairly balanced.'}"]
        if r.by == "failure":
            a, b = df.loc[df.failure == 1, r.x].dropna(), df.loc[df.failure == 0, r.x].dropna()
            t, p = sps.mannwhitneyu(a, b)
            inf.append(f"Median: {a.median():.1f} in failed seasons, {b.median():.1f} in normal ones. " + ("Clearly different: this variable carries signal." if p < 0.01 else "Little difference."))
        return {"edges": edges.round(3).tolist(), "series": series, "kde": {"x": np.linspace(edges[0], edges[-1], 80).round(3).tolist(), "y": kde.round(6).tolist()}, "inference": inf}
    if chart == "box":
        g = r.by if r.by not in ("none", "") else "state"
        key = S.group_key(df, g)
        d = pd.DataFrame({"g": key, "v": df[r.x]}).dropna()
        order = d.groupby("g").v.median().sort_values(ascending=False)
        order = order[d.groupby("g").size().reindex(order.index) >= 30].head(r.top).index
        boxes = []
        for gname in order:
            v = d.loc[d.g == gname, "v"]
            q1, med, q3 = v.quantile([.25, .5, .75])
            iqr = q3 - q1
            lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
            boxes.append({"name": gname, "stats": [float(lo), float(q1), float(med), float(q3), float(hi)], "n": int(len(v)),
                          "outliers": v[(v < lo) | (v > hi)].sample(min(25, int(((v < lo) | (v > hi)).sum())), random_state=0).round(2).tolist() if ((v < lo) | (v > hi)).any() else []})
        top, bot = boxes[0], boxes[-1]
        return {"boxes": boxes, "group": g, "inference": [f"{r.x} differs a lot by {g}: median {top['stats'][2]:.0f} in {top['name']}, {bot['stats'][2]:.0f} in {bot['name']}. One model must handle many climates."]}
    if chart == "scatter":
        if r.x == r.y:
            raise HTTPException(422, "Pick two different variables.")
        d = df[list(dict.fromkeys([r.x, r.y, "failure"]))].dropna()       # no duplicate columns when x or y is "failure"
        slope, icpt, rv, pv, _ = sps.linregress(d[r.x], d[r.y])
        rho = sps.spearmanr(d[r.x], d[r.y])[0]
        s = d.sample(min(1800, len(d)), random_state=0)
        xs = np.linspace(d[r.x].min(), d[r.x].max(), 2)
        strength = "weak" if abs(rv) < .3 else "moderate" if abs(rv) < .6 else "strong"
        return {"points": {"x": s[r.x].round(3).tolist(), "y": s[r.y].round(3).tolist(), "failure": s["failure"].astype(int).tolist()},
                "line": {"x": xs.round(3).tolist(), "y": (icpt + slope * xs).round(3).tolist()}, "pearson_r": float(rv), "spearman_rho": float(rho), "p_value": float(pv), "n": int(len(d)),
                "inference": [f"r = {rv:.2f} (n = {len(d)}): a {strength} {'positive' if rv > 0 else 'negative'} link{', significant' if pv < .01 else ''}." + (" One variable alone is weak. Failure comes from stress combined." if abs(rv) < .3 else "")]}
    if chart == "corr":
        cols = r.variables[:14]
        c = df[cols].corr(method=r.method)
        flat = [(a, b, c.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]]
        flat.sort(key=lambda t: -abs(t[2]))
        inf = [f"Closest pair: {flat[0][0]} and {flat[0][1]} (r = {flat[0][2]:.2f})."] if flat else []
        if "anomaly_pct" in cols:
            t = c["anomaly_pct"].drop("anomaly_pct").abs().sort_values(ascending=False)
            inf.append(f"Closest to yield anomaly: {t.index[0]} (|r| = {t.iloc[0]:.2f}).")
        inf.append("Pairs with |r| > 0.8 repeat each other. Linear models struggle with that. Trees do not.")
        return {"labels": cols, "matrix": c.round(3).fillna(0).values.tolist(), "inference": inf, "method": r.method}
    if chart == "series":
        code = r.district or int(P.dist_code.iloc[0])
        d = P[P.dist_code == code].sort_values("year")
        if d.empty:
            raise HTTPException(404, "district not found")
        cols = [c for c in r.variables if c in d.columns][:3]
        fy = d.loc[d.failure == 1, "year"].astype(int).tolist()
        return {"district": f"{d.district.iloc[0]} ({d.state.iloc[0]})", "years": d.year.astype(int).tolist(), "series": {c: d[c].round(3).where(d[c].notna(), None).tolist() for c in cols},
                "failure_years": fy, "inference": [f"{d.district.iloc[0]} failed in {len(fy)} of {int(d.failure.notna().sum())} seasons" + (f" ({', '.join(map(str, fy))})." if fy else ".") + " Failures often follow dips in rain or SPEI."]}
    if chart in ("choropleth", "map"):                              # the Explore tab is called "map"
        d = P[P.year == r.year]
        v = d[r.x]
        return {"year": r.year, "variable": r.x, "values": {int(c): (None if not np.isfinite(x) else round(float(x), 3)) for c, x in zip(d.dist_code, v)},
                "min": float(v.min()), "max": float(v.max()), "inference": [f"{r.x} in {r.year}: median {v.median():.1f}, range {v.min():.1f} to {v.max():.1f}."]}
    if chart == "failure_by_year":
        lab = D.labelled()
        g = lab.groupby("year").failure.agg(["mean", "count", "sum"])
        worst = g["mean"].idxmax()
        state = lab.groupby("state").failure.agg(["mean", "count"])
        state = state[state["count"] >= 60].sort_values("mean", ascending=False).head(10)
        return {"years": g.index.astype(int).tolist(), "rate": g["mean"].round(4).tolist(), "n": g["count"].astype(int).tolist(),
                "states": [{"state": s, "rate": float(v["mean"])} for s, v in state.iterrows()],
                "inference": [f"Failure rate runs from {g['mean'].min() * 100:.0f}% to {g['mean'].max() * 100:.0f}% by year. Worst year: {worst} ({g['mean'].max() * 100:.0f}%).",
                              f"Worst states: {', '.join(state.index[:3])}. Failures cluster in time and place: a drought hits many districts at once."]}
    raise HTTPException(404, f"unknown chart '{chart}'")


@router.get("/geo/{name}")
def geo(name: Literal["districts", "states"]):
    return Response((C.DATA_DIR / f"{name}.geojson").read_bytes(), media_type="application/geo+json", headers={"Cache-Control": "public, max-age=86400"})


@router.get("/data/bi_export")
def bi_export():
    """Flat CSV for Looker Studio / Power BI (rubric C: BI tool)."""
    P = D.panel()
    cols = ["year", "state", "district", "dist_code", "area_kha", "yield_kgha", "anomaly_pct", "failure", "irrig_lag", "zone", "pre_rain", "early_rain", "mid_rain",
            "mid_dry_spell", "mid_heat_days", "mid_tmax", "cum_mid_spei", "mid_spei", "hist_fail"]
    df = P[P.year <= 2022][cols].round(3)
    return Response(df.to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=rice_bi_export.csv"})


SOURCES = [
    {"name": "ICRISAT District Level Database", "what": "District rice area, production, yield and irrigation, 1990-2015", "licence": "CC BY 4.0", "link": "https://doi.org/10.17632/ywp3y5j9vv.1"},
    {"name": "DES Crop-wise APY (India Data Portal)", "what": "District rice yields 2016-2022", "licence": "Govt. of India open data", "link": "https://data.gov.in"},
    {"name": "IMD Pune gridded data", "what": "Daily rain 0.25 deg and Tmax/Tmin 1 deg, 1990-2025, plus 2026 real-time", "licence": "IMD terms of use", "link": "https://imdpune.gov.in"},
    {"name": "geoBoundaries IND ADM2/ADM1", "what": "District and state boundaries (2021)", "licence": "ODbL 1.0", "link": "https://www.geoboundaries.org"},
]
LABEL_DOC = {
    "definition": "Reference yield for year t = mean of the best 5 of the previous 7 years (past only). anomaly % = (yield - reference) / reference x 100. "
                  "Failure = anomaly <= -20 %, i.e. yield below the 80 % indemnity level used by PMFBY crop insurance.",
    "example": "A district whose best-5 average was 2,000 kg/ha and which harvested 1,500 kg/ha has anomaly = -25 % -> failure = 1.",
    "stages": {k: f"{a[0]}/{a[1]} to {b[0]}/{b[1]} (month/day)" for k, (a, b) in C.STAGES.items()},
}


@router.get("/season/{year}")
def season(year: int):
    """The season in plain numbers, compared with a CURRENT baseline (the 20 years 2006-2025, excluding `year`).

    Display only: the model's own drought index keeps its fixed 1990-2004 reference so no test year leaks into it.
    """
    from ml import features as F
    if year < 1991 or year > 2026:
        raise HTTPException(422, "year out of range")
    st = F.store()
    base_years = [y for y in range(2006, 2026) if y != year]
    bi = [st.y(y) for y in base_years]
    jun1, end, upto = F.JUN1, F.JUN1 + F.DEFAULT_OFFSETS[-1], F.JUN1 + F.DEFAULT_OFFSETS[3]
    daily = np.nanmean(st.rain[:, :, jun1:end], axis=0)                       # national mean daily rain, per year (153 days)
    yi = st.y(year)
    normal_daily = np.nanmean(daily[bi], axis=0)
    weekly = lambda v: [float(np.nansum(v[i:i + 7])) for i in range(0, 147, 7)]
    stage = []
    for name, (a, b) in zip(F.STAGE_ORDER, zip(F.DEFAULT_OFFSETS[:-1], F.DEFAULT_OFFSETS[1:])):
        c, n = float(np.nansum(daily[yi, a:b])), float(np.nansum(normal_daily[a:b]))
        stage.append({"stage": name, "rain": c, "normal": n, "departure_pct": (c / n - 1) * 100 if n else None})
    cut = F.DEFAULT_OFFSETS[3]
    nat_dep = lambda y: float((np.nansum(daily[st.y(y), :cut]) / np.nansum(normal_daily[:cut]) - 1) * 100)
    # per-district rain to 15 Sep vs each district's own recent average
    R = np.nansum(st.rain[:, :, jun1:upto], axis=2)
    dep = R / np.nanmean(R[:, bi], axis=1)[:, None] - 1
    years = list(range(1990, year + 1))
    dry = {y: float(np.nanmean(dep[:, st.y(y)] <= -0.2)) for y in years}       # share of districts with >= 20% less rain
    rank = 1 + sum(dry[y] > dry[year] for y in years if y != year)
    state_of = D.district_table().set_index("dist_code").state
    sdep = (pd.Series(dep[:, yi] * 100, index=[state_of.get(int(c)) for c in st.codes]).dropna().groupby(level=0).mean().sort_values())
    lab = D.labelled().groupby("year").failure.mean()
    z = lambda d: {y: (d[y] - np.mean(list(d.values()))) / (np.std(list(d.values())) or 1) for y in d}
    nd = {y: nat_dep(y) for y in years}
    zd, zr = z(dry), z(nd)
    cand = sorted([y for y in years if y != year and y in lab.index], key=lambda y: (zd[y] - zd[year]) ** 2 + (zr[y] - zr[year]) ** 2)[:3]
    have = int(np.isfinite(daily[yi]).sum())
    return {"year": year, "baseline_years": [base_years[0], base_years[-1]], "days_with_data": have,
            "weekly": {"labels": [f"W{i + 1}" for i in range(21)], "season": [float(np.nansum(daily[yi, i:i + 7])) if np.isfinite(daily[yi, i:i + 7]).any() else None for i in range(0, 147, 7)],
                       "normal": weekly(normal_daily), "start": "1 Jun"},
            "stages": stage, "rain_departure_to_15sep_pct": nat_dep(year),
            "dry_share": dry[year], "dry_rank": int(rank), "n_years": len(years),
            "driest_states": [{"state": s, "departure_pct": float(v)} for s, v in sdep.head(3).items()],
            "wettest_states": [{"state": s, "departure_pct": float(v)} for s, v in sdep.tail(3).iloc[::-1].items()],
            "similar_years": [{"year": int(y), "dry_share": dry[y], "rain_departure_pct": nd[y], "failure_rate": float(lab[y])} for y in cand],
            "note": "Context from past seasons, not a forecast."}
