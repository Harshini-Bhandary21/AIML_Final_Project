"""Predict page: 'Check my crop', what-if scenarios, national climate scenario, risk map, batch scoring, feedback."""
from __future__ import annotations

import io
import sqlite3
import time
from datetime import date
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ml import advisory as A
from ml import config as C
from ml import data as D
from ml import explain as X
from ml import features as F

router = APIRouter(prefix="/api", tags=["predict"])
IRRIG = {"rainfed": 0.15, "partial": 0.45, "irrigated": 0.80}


@router.get("/districts")
def districts():
    P = D.panel()
    d = P[P.year == 2026][["dist_code", "state", "district", "irrig_lag", "hist_fail"]].copy()
    geo = pd.read_json(C.DATA_DIR / "districts.geojson")
    cent = {f["properties"]["dist_code"]: (f["properties"]["lon"], f["properties"]["lat"]) for f in geo["features"]}
    d["lon"] = d.dist_code.map(lambda c: cent.get(int(c), (None, None))[0])
    d["lat"] = d.dist_code.map(lambda c: cent.get(int(c), (None, None))[1])
    d = d.sort_values(["state", "district"])
    return {"items": d.astype(object).where(d.notna(), None).round(3).to_dict("records")}


class WhatIf(BaseModel):
    rain_pct: dict[Literal["pre", "early", "mid", "late"], float] = {}
    d_t: float = Field(0.0, ge=-3, le=6)
    dry_spell_mid: int | None = Field(None, ge=0, le=60)
    heat_days_mid: int | None = Field(None, ge=0, le=46)
    warm_nights_mid: int | None = Field(None, ge=0, le=46)


class PredictReq(BaseModel):
    dist_code: int
    year: int = Field(2026, ge=1991, le=2026)
    sowing_date: date | None = None
    duration: Literal["short", "medium", "long"] = "medium"
    irrigation: Literal["district", "rainfed", "partial", "irrigated"] = "district"
    area_ha: float | None = Field(None, gt=0, le=10000)
    price_quintal: float = Field(A.DEFAULT_MSP_PER_QUINTAL, ge=500, le=10000)
    lang: Literal["en", "hi", "mr"] = "en"
    what_if: WhatIf | None = None


def _clip_rain(d: dict) -> dict:
    return {k: float(np.clip(1 + v / 100.0, 0.0, 3.0)) for k, v in d.items()}


def _predict(r: PredictReq, apply_what_if: bool = True) -> tuple[pd.Series, dict, dict]:
    shift = 0
    if r.sowing_date:
        shift = int(np.clip((r.sowing_date - date(r.year, 6, 1)).days, -14, 45))
    wi = r.what_if if apply_what_if else None
    overrides = {}
    if wi:
        for k, c in (("dry_spell_mid", "mid_dry_spell"), ("heat_days_mid", "mid_heat_days"), ("warm_nights_mid", "mid_warm_nights")):
            if getattr(wi, k) is not None:
                overrides[c] = float(getattr(wi, k))
    irrig = None if r.irrigation == "district" else IRRIG[r.irrigation]
    try:
        feats, info = F.district_features(r.dist_code, r.year, shift=shift, duration=r.duration, irrig=irrig,
                                          rain_mult=_clip_rain(wi.rain_pct) if wi and wi.rain_pct else None,
                                          d_t={s: wi.d_t for s in F.STAGE_ORDER} if wi and wi.d_t else None, overrides=overrides or None)
    except KeyError:
        raise HTTPException(404, "district / year not found")
    sc = A.score(feats, r.dist_code, r.year, r.area_ha, r.price_quintal)
    return feats, info, sc | {"shift_days": shift}


@router.post("/predict")
def predict(r: PredictReq):
    t0 = time.time()
    feats, info, sc = _predict(r)
    cols = D.default_features()
    X1 = pd.DataFrame([feats[cols].astype(float).values], columns=cols)
    loc = X.local_explanation(A.champion()["clf"], "rf_clf", X1, k=10)
    reasons = A.reasons(loc["items"], r.lang)
    P = D.panel()
    row = P[(P.dist_code == r.dist_code) & (P.year == r.year)].iloc[0]
    hist = P[(P.dist_code == r.dist_code) & P.failure.notna()]
    approx = sc["shift_days"] != 0 or r.duration != "medium"
    base = None
    if r.what_if or approx or r.irrigation != "district":
        base_req = PredictReq(dist_code=r.dist_code, year=r.year, area_ha=r.area_ha, price_quintal=r.price_quintal)
        _, _, bs = _predict(base_req, False)
        base = {"p_failure": bs["p_failure"], "risk": bs["risk"]}
    return {"district": {"dist_code": r.dist_code, "name": row.district, "state": row.state}, "year": r.year, **sc,
            "risk_label": A.UI[r.lang][sc["risk"]], "reasons": reasons, "actions": A.actions(feats, sc["p_failure"], r.lang), "explanation": loc,
            "weather": info, "baseline": base, "approximate": approx,
            "note": ("A custom sowing date or variety moves the growth stages. The model learned fixed dates, so this is approximate." if approx else None),
            "history": {"seasons": int(len(hist)), "failures": int(hist.failure.sum()),
                        "recent": [{"year": int(y), "anomaly_pct": None if not np.isfinite(a) else float(a), "failure": int(f)}
                                   for y, a, f in zip(hist.year.tail(10), hist.anomaly_pct.tail(10), hist.failure.tail(10))]},
            "thresholds": {"amber": C.AMBER, "red": C.RED}, "ms": round((time.time() - t0) * 1000)}


# ------------------------------------------------------------------------------------ map and national scenario
@lru_cache(maxsize=64)
def _baseline_map(year: int) -> pd.DataFrame:
    """Risk per district for `year`. 2005-2022: honest out-of-sample (forward-chaining) predictions; else the champion."""
    P = D.panel()
    d = P[P.year == year][["dist_code", "state", "district", "failure", "anomaly_pct"]].copy()
    pr = pd.read_parquet(C.DATA_DIR / "predictions_holdout.parquet")
    pr = pr[pr.year == year].set_index("dist_code").p
    if len(pr):
        d["p"] = d.dist_code.map(pr)
        d["source"] = "Out-of-sample forecast (model trained only on earlier years)"
    else:
        cols = D.default_features()
        d["p"] = A.champion()["clf"].predict_proba(P[P.year == year][cols].astype(float))[:, 1]
        d["source"] = "Champion model (trained on 1990-2022)"
    return d


@router.get("/map/risk")
def map_risk(year: int = 2026):
    if year < 1990 or year > 2026:
        raise HTTPException(422, "year out of range")
    d = _baseline_map(year)
    items, counts = [], {"Red": 0, "Amber": 0, "Green": 0}
    for c, p, f in zip(d.dist_code, d.p, d.failure):
        ok = bool(np.isfinite(p))
        rk = A.band(float(p)) if ok else None
        if rk:
            counts[rk] += 1
        items.append({"dist_code": int(c), "p": round(float(p), 4) if ok else None, "risk": rk, "actual": int(f) if np.isfinite(f) else None})
    return {"year": year, "source": d.source.iloc[0] if len(d) else "", "items": items, "counts": counts, "n": sum(counts.values())}


class NationalReq(BaseModel):
    year: int = Field(2026, ge=1991, le=2026)
    rain_pct: float = Field(0.0, ge=-50, le=50)
    d_t: float = Field(0.0, ge=-1, le=4)


@router.post("/scenario/national")
def scenario_national(r: NationalReq):
    """Re-score every district under a national monsoon-rain / warming shift and compare with the observed baseline."""
    base = A.champion()["clf"]
    cols = D.default_features()
    P = D.panel()
    b = P[P.year == r.year]
    p0 = base.predict_proba(b[cols].astype(float))[:, 1]
    sc = F.national_features(r.year, r.rain_pct, r.d_t)
    p1 = base.predict_proba(sc[cols].astype(float))[:, 1]
    # when no shift is requested, the stored features give the exact baseline; the recomputed ones differ slightly (float16 store)
    cnt = lambda p: {k: int(sum(A.band(x) == k for x in p)) for k in ("Red", "Amber", "Green")}
    moved = int(sum(A.band(a) != "Red" and A.band(c) == "Red" for a, c in zip(p0, p1)))
    return {"year": r.year, "rain_pct": r.rain_pct, "d_t": r.d_t, "baseline_counts": cnt(p0), "scenario_counts": cnt(p1), "moved_to_red": moved,
            "mean_p_baseline": float(p0.mean()), "mean_p_scenario": float(p1.mean()),
            "items": [{"dist_code": int(c), "p0": round(float(a), 4), "p1": round(float(d), 4), "risk1": A.band(d)} for c, a, d in zip(sc.dist_code, p0, p1)],
            "note": "Weather features are rebuilt with the shift. History and state context stay as observed. A what-if, not a forecast."}


# ------------------------------------------------------------------------------------ batch scoring
@router.post("/predict/batch")
async def predict_batch(file: UploadFile):
    raw = await file.read()
    if len(raw) > C.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file larger than 5 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(422, "could not read the CSV")
    if not {"dist_code", "year"} <= set(df.columns):
        raise HTTPException(422, "CSV needs the columns dist_code and year (optional: rain_pct, d_t)")
    df = df.head(500)
    out = []
    for r in df.itertuples():
        try:
            req = PredictReq(dist_code=int(r.dist_code), year=int(r.year),
                             what_if=WhatIf(rain_pct={"mid": float(getattr(r, "rain_pct", 0) or 0)}, d_t=float(getattr(r, "d_t", 0) or 0)))
            _, _, sc = _predict(req)
            out.append({"dist_code": r.dist_code, "year": r.year, "p_failure": round(sc["p_failure"], 4), "risk": sc["risk"]})
        except Exception as e:
            out.append({"dist_code": r.dist_code, "year": r.year, "p_failure": None, "risk": f"error: {getattr(e, 'detail', e)}"})
    return Response(pd.DataFrame(out).to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=scored.csv"})


# ------------------------------------------------------------------------------------ feedback loop
DB = "/tmp/rice_feedback.sqlite"


def _db():
    con = sqlite3.connect(DB)
    con.execute("create table if not exists feedback (ts text, dist_code int, year int, outcome text, comment text)")
    return con


class FeedbackReq(BaseModel):
    dist_code: int
    year: int = Field(2026, ge=2020, le=2030)
    outcome: Literal["failed", "normal"]
    comment: str | None = Field(None, max_length=200)


@router.post("/feedback")
def feedback(r: FeedbackReq):
    """Human-in-the-loop: district + year + outcome only. No names, phone numbers or emails are collected."""
    con = _db()
    con.execute("insert into feedback values (?,?,?,?,?)", (time.strftime("%Y-%m-%d %H:%M"), r.dist_code, r.year, r.outcome, r.comment))
    con.commit()
    return feedback_stats()


@router.get("/feedback/stats")
def feedback_stats():
    con = _db()
    rows = con.execute("select dist_code, year, outcome from feedback").fetchall()
    ok = 0
    base = _baseline_map(2026)
    pm = dict(zip(base.dist_code, base.p))
    for c, y, o in rows:
        p = pm.get(c)
        if p is not None and y == 2026:
            ok += int((p >= C.AMBER) == (o == "failed"))
    return {"reports": len(rows), "failed": sum(o == "failed" for _, _, o in rows), "agree_with_model": ok}
