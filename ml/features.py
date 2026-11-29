"""Stage-stress features recomputed LIVE from daily weather for any sowing date / variety duration / weather scenario.

The training panel used fixed calendar stages (pre 1-30 Jun, early 1-31 Jul, mid 1 Aug-15 Sep, late 16 Sep-31 Oct).
Here the same four stages are expressed as offsets from the nursery sowing date (default 1 Jun) so a user can move
them.  Variety duration stretches or shrinks every stage.  With the default inputs this code reproduces the panel
(see tests/test_features.py).  Reference statistics (z-scores, SPEI) always use the district's own 1990-2004 climate,
exactly as in training, so no information from the target year leaks into the normals.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

N_DAYS = 200
JUN1 = 17                                          # store index of 1 June
DEFAULT_OFFSETS = [0, 30, 61, 107, 153]            # stage boundaries as days after 1 Jun: pre|early|mid|late
STAGE_ORDER = ["pre", "early", "mid", "late"]
DURATION_SCALE = {"short": 0.88, "medium": 1.0, "long": 1.12}
Z_BASE = ["pre_rain", "early_rain", "mid_rain", "early_dry_spell", "mid_dry_spell", "early_heat_days", "mid_heat_days",
          "mid_tmax", "mid_rainy_days", "cum_mid_wbal"]


@dataclass
class Store:
    codes: np.ndarray
    years: np.ndarray
    lat: np.ndarray
    rain: np.ndarray    # (district, year, day) float32
    tmax: np.ndarray
    tmin: np.ndarray

    def d(self, code: int) -> int:
        return int(np.flatnonzero(self.codes == code)[0])

    def y(self, year: int) -> int:
        return int(np.flatnonzero(self.years == year)[0])


@lru_cache(maxsize=1)
def store() -> Store:
    z = np.load(C.DATA_DIR / "weather_season.npz")
    return Store(z["dist_code"], z["years"], z["lat"], z["rain"].astype("float32"), z["tmax"].astype("float32"),
                 z["tmin"].astype("float32"))


def hargreaves_pet(tmax, tmin, lat_deg, doy):
    """FAO-56 Hargreaves reference evapotranspiration in mm/day (same formula as the training pipeline)."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    ra = 24 * 60 / np.pi * 0.082 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    tmean = (tmax + tmin) / 2
    return np.maximum(0.0023 * 0.408 * ra * (tmean + 17.8) * np.sqrt(np.clip(tmax - tmin, 0, None)), 0)


def _doy(year: int) -> np.ndarray:
    return (pd.Timestamp(year, 5, 15) + pd.to_timedelta(np.arange(N_DAYS), "D")).day_of_year.values


def bounds(shift_days: int = 0, duration: str = "medium") -> list[tuple[int, int]]:
    """[start, end) store-day indices of the four stages for a sowing shift (days after 1 Jun) and variety duration."""
    f = DURATION_SCALE[duration]
    edges = [JUN1 + shift_days + int(round(o * f)) for o in DEFAULT_OFFSETS]
    return [(edges[i], edges[i + 1]) for i in range(4)]


def _longest_run(mask: np.ndarray) -> np.ndarray:
    """Longest run of True along the last axis (vectorised over leading axes)."""
    best = np.zeros(mask.shape[:-1], dtype=np.int16)
    cur = np.zeros_like(best)
    for i in range(mask.shape[-1]):
        cur = np.where(mask[..., i], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def stage_metrics(rain, tmax, tmin, pet, lo: int, hi: int) -> dict[str, np.ndarray]:
    """The 10 stage statistics for days [lo, hi) of arrays shaped (..., day). NaN if >20% of the window is missing."""
    r, tx, tn, pe = rain[..., lo:hi], tmax[..., lo:hi], tmin[..., lo:hi], pet[..., lo:hi]
    miss = np.isnan(r).mean(-1) > 0.2
    out = {"rain": np.nansum(r, -1), "rainy_days": (r >= 2.5).sum(-1), "heavy_rain_days": (r >= 64.5).sum(-1),
           "dry_spell": _longest_run(r < 2.5), "tmax": np.nanmean(tx, -1), "tmin": np.nanmean(tn, -1),
           "heat_days": (tx >= 35).sum(-1), "warm_nights": (tn >= 25).sum(-1),
           "gdd": np.nansum(np.clip((tx + tn) / 2 - 10, 0, None), -1), "wbal": np.nansum(r - pe, -1)}
    return {k: np.where(miss, np.nan, v.astype("float64")) for k, v in out.items()}


def _pet(st: Store, di: int, years_idx, tmax, tmin):
    doy = np.stack([_doy(int(st.years[i])) for i in years_idx])           # (year, day)
    return hargreaves_pet(tmax, tmin, float(st.lat[di]), doy)


def fit_spei_params(ref: np.ndarray) -> np.ndarray:
    """Fit a 3-parameter log-logistic (fisk) on reference-year values.  Returns [c, loc, scale, mean, std];
    c is NaN when the fit is impossible, in which case a normal approximation (mean, std) is used instead."""
    ref = ref[np.isfinite(ref)]
    if len(ref) < 8:
        return np.full(5, np.nan)
    mean, sd = float(ref.mean()), float(ref.std() or 1.0)
    try:
        c, loc, scale = stats.fisk.fit(ref, loc=ref.min() - 1e-3 - 0.1 * ref.std())
        return np.array([c, loc, scale, mean, sd])
    except Exception:
        return np.array([np.nan, np.nan, np.nan, mean, sd])


def apply_spei(params: np.ndarray, v) -> np.ndarray:
    """Map values to standard-normal SPEI using fitted params (shape (5,) or (n,5) matching v)."""
    params = np.atleast_2d(params)
    v = np.asarray(v, dtype=float).reshape(-1)
    c, loc, scale, mean, sd = (params[:, i] for i in range(5))
    with np.errstate(all="ignore"):
        p_fisk = stats.fisk.cdf(v, c, loc=loc, scale=scale)
        p = np.where(np.isfinite(c), p_fisk, stats.norm.cdf((v - mean) / sd))
    out = stats.norm.ppf(np.clip(p, 0.001, 0.999))
    return np.where(np.isfinite(params[:, 3]), out, np.nan)


def stage_table(code: int, years: list[int], shift: int = 0, duration: str = "medium", rain_mult: dict | None = None,
                d_t: dict | None = None) -> dict[str, np.ndarray]:
    """Stage features for one district over several years. `rain_mult`/`d_t` map stage -> factor / deg C and are applied
    to the daily series of the FIRST year in `years` only when it is the scenario year (callers pass them for 1 year)."""
    st = store()
    di = st.d(code)
    yi = [st.y(y) for y in years]
    rain, tmax, tmin = st.rain[di, yi].copy(), st.tmax[di, yi].copy(), st.tmin[di, yi].copy()
    bs = bounds(shift, duration)
    for si, name in enumerate(STAGE_ORDER):          # apply what-if perturbations to the daily weather
        lo, hi = bs[si]
        if rain_mult and name in rain_mult:
            rain[:, lo:hi] *= rain_mult[name]
        if d_t and name in d_t:
            tmax[:, lo:hi] += d_t[name]
            tmin[:, lo:hi] += d_t[name]
    pet = _pet(st, di, yi, tmax, tmin)
    out: dict[str, np.ndarray] = {}
    for si, name in enumerate(STAGE_ORDER):
        m = stage_metrics(rain, tmax, tmin, pet, *bs[si])
        out.update({f"{name}_{k}": v for k, v in m.items()})
    out["cum_mid_wbal"] = out["pre_wbal"] + out["early_wbal"] + out["mid_wbal"]
    return out


def district_features(code: int, year: int, *, shift: int = 0, duration: str = "medium", irrig: float | None = None,
                      rain_mult: dict | None = None, d_t: dict | None = None, overrides: dict | None = None
                      ) -> tuple[pd.Series, dict]:
    """Full 79-feature vector for (district, year) under the given scenario + a dict of display info.

    * stage statistics, SPEI and z-scores are recomputed from daily weather;
    * history / state / neighbour / target-encoded context are taken from the stored panel row (they do not depend on
      the sowing date), except interactions which are rebuilt from the new inputs.
    """
    from . import data as D
    P = D.panel()
    row = P[(P.dist_code == code) & (P.year == year)]
    if row.empty:
        raise KeyError(f"no panel row for district {code} year {year}")
    base = row.iloc[0].copy()
    ref_years = list(range(C.REF_YEARS[0], C.REF_YEARS[1] + 1))
    cur = stage_table(code, [year], shift, duration, rain_mult, d_t)
    ref = stage_table(code, ref_years, shift, duration)
    feats = base.copy()
    for k, v in cur.items():
        feats[k] = float(v[0])
    # SPEI: reference distribution = the same window in 1990-2004, never the target year
    for var, name in (("pre_wbal", "pre_spei"), ("early_wbal", "early_spei"), ("mid_wbal", "mid_spei"), ("cum_mid_wbal", "cum_mid_spei")):
        feats[name] = float(apply_spei(fit_spei_params(ref[var]), cur[var])[0])
    # z-scores against the district's own 1990-2004 values of the same window
    for c in Z_BASE:
        mu, sd = np.nanmean(ref[c]), np.nanstd(ref[c], ddof=1)
        feats["z_" + c] = float((cur[c][0] - mu) / sd) if sd and np.isfinite(sd) else np.nan
    if irrig is not None:
        feats["irrig_lag"] = irrig
    if overrides:
        for k, v in overrides.items():
            feats[k] = v
        for c in Z_BASE:                              # keep z-scores consistent with any overridden stage statistic
            if c in overrides:
                sd = np.nanstd(ref[c], ddof=1)
                feats["z_" + c] = float((overrides[c] - np.nanmean(ref[c])) / sd) if sd and np.isfinite(sd) else np.nan
    gap = 1 - (feats["irrig_lag"] if np.isfinite(feats["irrig_lag"]) else float(P.irrig_lag.median()))
    feats["ix_spei_gap"] = gap * (-feats["cum_mid_spei"])
    feats["ix_dry_gap"] = gap * feats["z_mid_dry_spell"]
    feats["ix_heat_gap"] = gap * feats["z_mid_heat_days"]
    feats["ix_deficit_heat"] = max(-feats["z_mid_rain"], 0) * max(feats["z_mid_heat_days"], 0) if np.isfinite(feats["z_mid_rain"]) and np.isfinite(feats["z_mid_heat_days"]) else np.nan
    feats["ix_state_gap"] = gap * feats["st_dry_cum_mid_spei"]
    info = {"stages": {n: {m: (None if not np.isfinite(feats[f"{n}_{m}"]) else float(feats[f"{n}_{m}"])) for m in ("rain", "dry_spell", "heat_days", "tmax")}
                       for n in STAGE_ORDER},
            "normal_stage_rain": {n: float(np.nanmean(ref[f"{n}_rain"])) for n in STAGE_ORDER},
            "normal_stage_dry_spell": {n: float(np.nanmean(ref[f"{n}_dry_spell"])) for n in STAGE_ORDER},
            "normal_stage_heat_days": {n: float(np.nanmean(ref[f"{n}_heat_days"])) for n in STAGE_ORDER},
            "windows": [{"stage": n, "start_day_after_15may": lo, "end": hi} for n, (lo, hi) in zip(STAGE_ORDER, bounds(shift, duration))]}
    return feats, info


def national_features(year: int, rain_pct: float = 0.0, d_t: float = 0.0) -> pd.DataFrame:
    """Re-score every district of `year` under a national climate shift (monsoon rain +/- %, warming in deg C).

    Uses the stored default-window reference fits, so it stays fast (vectorised over districts).
    Only weather-derived columns change; history / state context stay as observed.
    """
    from . import data as D
    P = D.panel()
    rows = P[P.year == year].copy()
    st = store()
    yi = st.y(year)
    di = np.array([st.d(c) for c in rows.dist_code])
    rain = st.rain[di, yi][:, None, :] * (1 + rain_pct / 100.0)
    tmax = st.tmax[di, yi][:, None, :] + d_t
    tmin = st.tmin[di, yi][:, None, :] + d_t
    doy = _doy(year)[None, None, :]
    pet = hargreaves_pet(tmax, tmin, st.lat[di][:, None, None], doy)
    bs = bounds(0, "medium")
    cur: dict[str, np.ndarray] = {}
    for si, name in enumerate(STAGE_ORDER):
        m = stage_metrics(rain, tmax, tmin, pet, *bs[si])
        cur.update({f"{name}_{k}": v[:, 0] for k, v in m.items()})
    cur["cum_mid_wbal"] = cur["pre_wbal"] + cur["early_wbal"] + cur["mid_wbal"]
    ref = _national_reference()
    sp = spei_params()
    for var, name in (("pre_wbal", "pre_spei"), ("early_wbal", "early_spei"), ("mid_wbal", "mid_spei"), ("cum_mid_wbal", "cum_mid_spei")):
        rows[name] = apply_spei(sp[var][di], cur[var])
    for k, v in cur.items():
        if k in rows.columns:
            rows[k] = v
    for c in Z_BASE:
        mu, sd = ref[c]["mean"][di], ref[c]["std"][di]
        rows["z_" + c] = np.where(sd > 0, (cur[c] - mu) / np.where(sd > 0, sd, np.nan), np.nan)
    gap = 1 - rows.irrig_lag.fillna(P.irrig_lag.median())
    rows["ix_spei_gap"] = gap * (-rows.cum_mid_spei)
    rows["ix_dry_gap"] = gap * rows.z_mid_dry_spell
    rows["ix_heat_gap"] = gap * rows.z_mid_heat_days
    rows["ix_deficit_heat"] = (-rows.z_mid_rain).clip(lower=0) * rows.z_mid_heat_days.clip(lower=0)
    rows["ix_state_gap"] = gap * rows.st_dry_cum_mid_spei
    return rows


@lru_cache(maxsize=1)
def _national_reference() -> dict[str, dict[str, np.ndarray]]:
    """Mean/std over 1990-2004 of each z-score base variable, for every district (default windows)."""
    st = store()
    ys = [st.y(y) for y in range(C.REF_YEARS[0], C.REF_YEARS[1] + 1)]
    rain, tmax, tmin = st.rain[:, ys], st.tmax[:, ys], st.tmin[:, ys]
    doy = np.stack([_doy(int(st.years[i])) for i in ys])[None]
    pet = hargreaves_pet(tmax, tmin, st.lat[:, None, None], doy)
    tabs = {}
    for si, name in enumerate(STAGE_ORDER):
        m = stage_metrics(rain, tmax, tmin, pet, *bounds(0, "medium")[si])
        tabs.update({f"{name}_{k}": v for k, v in m.items()})
    tabs["cum_mid_wbal"] = tabs["pre_wbal"] + tabs["early_wbal"] + tabs["mid_wbal"]
    out = {c: {"mean": np.nanmean(v, 1), "std": np.nanstd(v, 1, ddof=1)} for c, v in tabs.items()}
    out["_ref_tables"] = tabs  # type: ignore[assignment]
    return out


@lru_cache(maxsize=1)
def spei_params() -> dict[str, np.ndarray]:
    """Per-district log-logistic fits for the default windows; computed once, then cached on disk (data/spei_params.npz)."""
    path = C.DATA_DIR / "spei_params.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    tabs = _national_reference()["_ref_tables"]  # type: ignore[index]
    out = {v: np.stack([fit_spei_params(tabs[v][i]) for i in range(tabs[v].shape[0])]) for v in
           ("pre_wbal", "early_wbal", "mid_wbal", "cum_mid_wbal")}
    np.savez_compressed(path, **out)
    return out
