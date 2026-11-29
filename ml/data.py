"""Data access: loads the exported panel once, defines feature groups and the live attribute dictionary."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from . import config as C

STAGE_NAMES = {"pre": "Pre-season (1-30 Jun, nursery / monsoon onset)", "early": "Early (1-31 Jul, transplanting & tillering)",
               "mid": "Mid (1 Aug-15 Sep, panicle initiation & flowering)", "late": "Late (16 Sep-31 Oct, grain filling)"}
METRIC_INFO = {  # suffix -> (description, unit)
    "rain": ("Total rainfall in the stage", "mm"), "rainy_days": ("Days with rain >= 2.5 mm", "days"),
    "heavy_rain_days": ("Days with rain >= 64.5 mm (IMD 'heavy')", "days"), "dry_spell": ("Longest run of days with rain < 2.5 mm", "days"),
    "tmax": ("Mean daily maximum temperature", "deg C"), "tmin": ("Mean daily minimum temperature", "deg C"),
    "heat_days": ("Days with Tmax >= 35 deg C", "days"), "warm_nights": ("Nights with Tmin >= 25 deg C", "days"),
    "gdd": ("Growing degree days (base 10 deg C)", "deg C-days"), "wbal": ("Water balance: rain minus Hargreaves PET", "mm"),
    "spei": ("Standardised Precipitation-Evapotranspiration Index (fitted on 1990-2004)", "z-score"),
}
SPECIAL = {
    "dist_code": ("District identifier (ICRISAT code)", "", "id"), "year": ("Harvest year of the kharif season", "year", "id"),
    "state": ("State name", "", "id"), "district": ("District name (2021 boundaries)", "", "id"),
    "yield_kgha": ("Rice yield (production / area)", "kg/ha", "target-source"), "area_kha": ("Rice sown area", "'000 ha", "context"),
    "irrig_share": ("Irrigated share of rice area, same year", "fraction", "context"),
    "anomaly_pct": ("Yield vs reference yield (best 5 of previous 7 years)", "%", "target"),
    "failure": ("1 if yield <= 80% of reference (anomaly <= -20%), else 0", "0/1", "target"),
    "ref_t": ("PMFBY-style reference yield (mean of best 5 of previous 7 years)", "kg/ha", "context"),
    "lag_anom": ("Last year's yield anomaly", "%", "history"), "lag2_anom": ("Anomaly two years ago", "%", "history"),
    "lag3_anom": ("Anomaly three years ago", "%", "history"), "mean_anom_3y": ("Mean anomaly of the last 3 years", "%", "history"),
    "lag_yield_rel": ("Last year's yield relative to the reference", "ratio", "history"),
    "ref_growth": ("Reference-yield growth over 5 years (technology trend)", "ratio", "history"),
    "log_area": ("log(1 + last year's rice area)", "log '000 ha", "context"),
    "irrig_lag": ("Last year's irrigated share (protective factor)", "fraction", "context"),
    "hist_fail": ("Share of earlier years that failed", "fraction", "history"), "hist_sd": ("Std-dev of earlier anomalies", "%", "history"),
    "fail_last5": ("Share of the last 5 years that failed", "fraction", "history"),
    "te_state_fail": ("State failure rate over earlier years (expanding mean)", "fraction", "history"),
    "te_state_anom": ("State mean anomaly over earlier years", "%", "history"),
    "te_dist_anom": ("District mean anomaly over earlier years", "%", "history"),
    "zone": ("Agro-climatic zone from K-means on 1990-2004 climate (no yield used)", "cluster", "context"),
    "cum_mid_wbal": ("Water balance accumulated from 1 Jun to 15 Sep", "mm", "weather"),
    "season_wbal": ("Water balance for the full season", "mm", "weather"),
    "cum_mid_spei": ("SPEI of the accumulated Jun-15 Sep water balance", "z-score", "weather"),
    "season_spei": ("SPEI of the full-season water balance", "z-score", "weather"),
}


@lru_cache(maxsize=1)
def panel() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_DIR / "panel.parquet")


@lru_cache(maxsize=1)
def champion_meta() -> dict:
    return json.load(open(C.DATA_DIR / "champion.json"))


def labelled(df: pd.DataFrame | None = None) -> pd.DataFrame:
    P = panel() if df is None else df
    return P[P.failure.notna()]


def describe_column(col: str) -> tuple[str, str, str]:
    """(description, unit, role) for any panel column."""
    if col in SPECIAL:
        return SPECIAL[col]
    for st in ("pre", "early", "mid", "late"):
        if col.startswith(st + "_"):
            suf = col[len(st) + 1:]
            if suf in METRIC_INFO:
                d, u = METRIC_INFO[suf]
                role = "feature" if st != "late" else "late-season"
                return f"{d} - {STAGE_NAMES[st].split(' (')[0]} stage", u, role
    if col.startswith("z_"):
        return f"District z-score of {col[2:]} vs its own 1990-2004 climate", "z-score", "weather"
    if col.startswith("zs_"):
        return f"District z-score of {col[3:]} (water balance) vs 1990-2004", "z-score", "weather"
    if col.startswith("st_dry_"):
        return f"Share of districts in the same state with {col[7:]} <= -1 (drought)", "fraction", "context"
    if col.startswith("st_"):
        return f"State mean of {col[3:]} (same season, all districts)", "", "context"
    if col.startswith("nb_"):
        return f"Mean of {col[3:]} over the 5 nearest districts", "", "context"
    if col.startswith("ix_"):
        return "Interaction: irrigation gap x weather stress", "", "interaction"
    if col.startswith("avg_"):
        return f"Monthly aggregate {col[4:]} (averages-only feature set)", "", "weather"
    if col.startswith("zone_"):
        return f"One-hot flag for agro-climatic zone {col[5:]}", "0/1", "context"
    if col in ("wb_2m", "wb_15m"):
        return "Water balance over a shorter window (Jul-15 Sep / Aug-15 Sep)", "mm", "weather"
    return col, "", "other"


def feature_groups() -> dict[str, list[str]]:
    """Toggle-able feature groups for the Train Lab (only columns that exist in the champion's 79 features, plus 'late')."""
    f = champion_meta()["features"]
    take = lambda pred: [c for c in f if pred(c)]
    g = {
        "pre_stage": take(lambda c: c.startswith("pre_") and not c.endswith("spei")),
        "early_stage": take(lambda c: c.startswith("early_") and not c.endswith("spei")),
        "mid_stage": take(lambda c: c.startswith("mid_") and not c.endswith("spei")),
        "spei": take(lambda c: c.endswith("spei") and not c.startswith(("st_", "nb_"))),
        "z_scores": take(lambda c: c.startswith("z_")),
        "history": take(lambda c: c in ("lag_anom", "lag2_anom", "lag3_anom", "mean_anom_3y", "lag_yield_rel", "ref_growth", "hist_fail",
                                        "hist_sd", "fail_last5") or c.startswith("te_")),
        "irrigation_area_zone": take(lambda c: c in ("irrig_lag", "log_area") or c.startswith("zone_")),
        "state_context": take(lambda c: c.startswith("st_")),
        "neighbours": take(lambda c: c.startswith("nb_")),
        "interactions": take(lambda c: c.startswith("ix_")),
    }
    g["late_stage (full-season, NOT available for early warning)"] = [c for c in panel().columns
                                                                       if c.startswith("late_") or c in ("season_wbal", "season_spei", "late_spei")]
    covered = {c for v in g.values() for c in v}
    missing = [c for c in f if c not in covered]
    if missing:
        g["other"] = missing
    return g


def default_features() -> list[str]:
    return list(champion_meta()["features"])


def dictionary() -> list[dict]:
    """Attribute dictionary computed live from the data (type, unit, role, range, missing %, unique)."""
    P = panel()
    feats = set(default_features())
    out = []
    for c in P.columns:
        s = P[c]
        desc, unit, role = describe_column(c)
        if c in feats and role not in ("history", "context", "interaction"):
            role = "feature" if role in ("feature", "weather") else role
        numeric = pd.api.types.is_numeric_dtype(s)
        out.append({"name": c, "description": desc, "unit": unit, "role": role, "dtype": str(s.dtype),
                    "used_by_champion": c in feats, "missing_pct": round(float(s.isna().mean() * 100), 1),
                    "unique": int(s.nunique()), "min": None if not numeric or s.dropna().empty else round(float(s.min()), 3),
                    "max": None if not numeric or s.dropna().empty else round(float(s.max()), 3),
                    "mean": None if not numeric or s.dropna().empty else round(float(s.mean()), 3)})
    return out


def district_table() -> pd.DataFrame:
    P = panel()
    return P.drop_duplicates("dist_code")[["dist_code", "state", "district", "zone"]].reset_index(drop=True)
