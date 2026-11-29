"""Step 3: growth-stage climate-stress features per district-year (kharif rice).

Stages (approximate national kharif rice calendar):
  pre   1 Jun - 30 Jun   nursery / monsoon onset
  early 1 Jul - 31 Jul   transplanting -> tillering
  mid   1 Aug - 15 Sep   panicle initiation -> flowering
  late 16 Sep - 31 Oct   grain filling -> maturity
Per stage: total rain, rainy days (>=2.5 mm), heavy-rain days (>=64.5 mm, IMD), longest dry spell (<2.5 mm),
mean Tmax/Tmin, heat days (Tmax>=35 C), warm nights (Tmin>=25 C), GDD (base 10 C),
water balance D = P - PET (Hargreaves) and SPEI (log-logistic fit on reference years 1990-2004 only).
Also builds the 'averages-only' feature set (monthly Jun-Oct means) used in the ablation.
Output: data/processed/features.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
STAGES = {"pre": ((6, 1), (6, 30)), "early": ((7, 1), (7, 31)), "mid": ((8, 1), (9, 15)), "late": ((9, 16), (10, 31))}
REF_YEARS = (1990, 2004)   # SPEI reference period: before every test year (2005-2015)


def hargreaves_pet(tmax, tmin, lat_deg, doy):
    """FAO-56 Hargreaves PET (mm/day)."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    ra = 24 * 60 / np.pi * 0.082 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    tmean = (tmax + tmin) / 2
    return np.maximum(0.0023 * 0.408 * ra * (tmean + 17.8) * np.sqrt(np.clip(tmax - tmin, 0, None)), 0)


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def spei_series(d: pd.Series, ref_mask: pd.Series) -> pd.Series:
    """Fit a 3-parameter log-logistic (fisk) on reference years, map every year to a standard normal value."""
    ref = d[ref_mask].dropna()
    if len(ref) < 8:
        return pd.Series(np.nan, index=d.index)
    try:
        c, loc, scale = stats.fisk.fit(ref, loc=ref.min() - 1e-3 - 0.1 * ref.std())
        p = stats.fisk.cdf(d, c, loc=loc, scale=scale)
    except Exception:
        p = stats.norm.cdf((d - ref.mean()) / ref.std())
    return pd.Series(stats.norm.ppf(np.clip(p, 0.001, 0.999)), index=d.index)


def main():
    z = np.load(PROC / "district_daily_weather.npz")
    dates = pd.to_datetime(z["dates"])
    codes, lat = z["dist_code"], z["lat"]
    rain, tmax, tmin = z["rain"], z["tmax"], z["tmin"]
    doy = dates.dayofyear.values
    rows = []
    for k, code in enumerate(codes):
        pet = hargreaves_pet(tmax[k], tmin[k], float(lat[k]), doy)
        for yr in range(dates.year.min(), dates.year.max() + 1):
            rec = {"dist_code": int(code), "year": yr}
            for st, ((m0, d0), (m1, d1)) in STAGES.items():
                sel = (dates >= pd.Timestamp(yr, m0, d0)) & (dates <= pd.Timestamp(yr, m1, d1))
                r, tx, tn, pe = rain[k, sel], tmax[k, sel], tmin[k, sel], pet[sel]
                rec.update({
                    f"{st}_rain": np.nansum(r), f"{st}_rainy_days": int((r >= 2.5).sum()),
                    f"{st}_heavy_rain_days": int((r >= 64.5).sum()), f"{st}_dry_spell": longest_run(r < 2.5),
                    f"{st}_tmax": np.nanmean(tx), f"{st}_tmin": np.nanmean(tn),
                    f"{st}_heat_days": int((tx >= 35).sum()), f"{st}_warm_nights": int((tn >= 25).sum()),
                    f"{st}_gdd": np.nansum(np.clip((tx + tn) / 2 - 10, 0, None)),
                    f"{st}_wbal": np.nansum(r - pe),
                })
            season = (dates >= pd.Timestamp(yr, 6, 1)) & (dates <= pd.Timestamp(yr, 10, 31))
            rec["season_wbal"] = np.nansum(rain[k, season] - pet[season])
            for mo, name in zip(range(6, 11), ["jun", "jul", "aug", "sep", "oct"]):   # averages-only set
                sm = (dates.year == yr) & (dates.month == mo)
                rec[f"avg_{name}_rain"] = np.nansum(rain[k, sm])
                rec[f"avg_{name}_tmax"] = np.nanmean(tmax[k, sm])
                rec[f"avg_{name}_tmin"] = np.nanmean(tmin[k, sm])
            rows.append(rec)
    f = pd.DataFrame(rows)
    # cumulative water balance to the end of each stage (SPEI-like accumulation)
    f["cum_mid_wbal"] = f.pre_wbal + f.early_wbal + f.mid_wbal
    ref = f.year.between(*REF_YEARS)
    for col in ["pre_wbal", "early_wbal", "mid_wbal", "late_wbal", "cum_mid_wbal", "season_wbal"]:
        out = col.replace("_wbal", "_spei")
        f[out] = np.nan
        for code, g in f.groupby("dist_code"):
            f.loc[g.index, out] = spei_series(g[col], ref[g.index]).values
    f.to_csv(PROC / "features.csv", index=False)
    print("saved features:", f.shape)
    validate(f)


def validate(f):
    """Independent check: IMD-derived monthly rain vs the monthly rainfall columns shipped in the ICRISAT file."""
    import glob, json
    ic = pd.read_excel(glob.glob(str(ROOT / "data/raw/icrisat/*/*.xls"))[0])
    rows = []
    for mo, name in zip(["JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER"], ["jun", "jul", "aug", "sep", "oct"]):
        x = ic[["Dist Code", "Year", f"{mo} PERCIPITATION (Millimeters)"]].rename(
            columns={"Dist Code": "dist_code", "Year": "year", f"{mo} PERCIPITATION (Millimeters)": "icrisat"})
        x = x.merge(f[["dist_code", "year", f"avg_{name}_rain"]].rename(columns={f"avg_{name}_rain": "imd"}),
                    on=["dist_code", "year"]).dropna()
        rows.append(x[(x.icrisat >= 0)])
    v = pd.concat(rows)
    out = {"rain_r": float(np.corrcoef(v.icrisat, v.imd)[0, 1]), "n": int(len(v)), "districts": int(f.dist_code.nunique())}
    (ROOT / "outputs").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "outputs/data_validation.json", "w"))
    print("validation vs ICRISAT monthly rain:", out)


if __name__ == "__main__":
    main()
