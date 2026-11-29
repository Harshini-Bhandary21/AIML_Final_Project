"""Step 1b: extend the rice yield table to the most recent official year with DES APY district data.

Input : data/raw/apy/apy_crop_wise.csv
        (Directorate of Economics & Statistics, Crop-wise Area-Production-Yield, 1997-98 to 2022-23, via India Data
        Portal: https://ckandev.indiadataportal.com/dataset/area-production-yield-apy)
        data/processed/rice_yield.csv (ICRISAT 1990-2015, step 1), data/processed/district_match.csv (step 2)
Output: data/processed/rice_yield_extended.csv  (ICRISAT 1990-2015 + DES 2016-2022, same PMFBY failure label)
        outputs/apy_icrisat_check.json             (agreement of the two sources on the overlap years)

* Rice is summed over all seasons (kharif, autumn, winter, summer, rabi), the same definition ICRISAT uses.
* Districts are matched by name to the same (namesake) district polygon used for the weather, within the state.
* Harmonisation: for each district the median DES/ICRISAT yield ratio on 2005-2015 is computed; if DES differs by
  more than 10% (boundary splits), DES yields are rescaled to the ICRISAT level so the reference yield has no seam.
"""
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data/processed", ROOT / "outputs"
spec = __import__("importlib.util").util.spec_from_file_location("s1", Path(__file__).with_name("01_build_yield_table.py"))
S1 = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(S1)

# poly_name (geoBoundaries / ICRISAT side)  ->  APY district name (renamed or respelled districts)
ALIAS = {
    "Kadapa(YSR)": "Y.S.R. Kadapa", "Karimganj": "Sribhumi", "Koriya": "Korea", "Baloda Bazar": "Balodabazar-Bhatapara",
    "The Dangs": "Dangs", "Dohad": "Dahod", "Gurgaon": "Gurugram", "Mewat": "Nuh",
    "Purbi Singhbhum": "East Singhbum", "Pashchimi Singhbhum": "West Singhbhum", "Mysore": "Mysuru",
    "Bellary": "Ballari", "Belgaum": "Belagavi", "Gulbarga": "Kalaburagi", "Ramanagara": "Bengaluru South",
    "Hoshangabad": "Narmadapuram", "Bid": "Beed", "Osmanabad": "Dharashiv",
    "Baleshwar": "Balasore", "Subarnapur": "Sonepur", "Muktsar": "Sri Muktsar Sahib", "Allahabad": "Prayagraj",
    "Mahamaya Nagar": "Hathras", "Jyotiba Phule Nagar": "Amroha", "Sant Ravidas Nagar (Bhadohi)": "Bhadohi",
    "Kanshiram Nagar": "Kasganj", "Garhwal": "Pauri Garhwal", "South Twenty Four Parganas": "South 24 Parganas",
    "North Twenty Four Parganas": "North 24 Parganas", "Barddhaman": "Purba Bardhaman", "Hugli": "Hooghly",
    "Koch Bihar": "Cooch Behar", "Anantapur": "Ananthapuramu", "Shimoga": "Shivamogga", "Ahmadnagar": "Ahilyanagar",
    "Firozpur": "Ferozepur", "Faizabad": "Ayodhya",
}
# aliases that are only valid in one state (the same name exists elsewhere)
ALIAS_BY_STATE = {("Maharashtra", "Raigarh"): "Raigad", ("Chhattisgarh", "Balrampur"): "Balrampur-Ramanujganj"}
ALIAS_BY_DISTRICT = {"Bangalore (Rural)": "Bengaluru Rural", "Bangalore (Urban)": "Bengaluru Urban"}
FIRST_NEW_YEAR = 2016
norm = lambda s: re.sub(r"[^a-z]", "", str(s).lower())


def apy_rice():
    a = pd.read_csv(ROOT / "data/raw/apy/apy_crop_wise.csv")
    r = a[(a.crop_name == "Rice") & ~a.season.isin(["Total", "Whole Year"])].copy()
    r["year"] = r.year.str[:4].astype(int)
    return r


def match(r, m):
    """Map (state, APY district) -> ICRISAT dist_code via the namesake polygon of step 2."""
    out, miss = {}, []
    for st, g in m.groupby("poly_state"):
        names = r.loc[r.state_name == st, "district_name"].unique()
        cand = {norm(n): n for n in names}
        for row in g.itertuples():
            wants = [ALIAS_BY_DISTRICT.get(row.district), ALIAS_BY_STATE.get((st, row.poly_name)),
                     ALIAS.get(row.poly_name), row.poly_name, row.district]
            want = next(w for w in wants if w)
            hit = next((cand[norm(w)] for w in wants if w and norm(w) in cand), None)
            if hit is None:
                c = difflib.get_close_matches(norm(want), list(cand), 1, 0.85)
                hit = cand[c[0]] if c else None
            if hit is None: miss.append(f"{st}/{row.district}")
            else: out[(st, hit)] = row.dist_code
    return out, miss


def main():
    ic = pd.read_csv(PROC / "rice_yield.csv")
    m = pd.read_csv(PROC / "district_match.csv")
    r = apy_rice()
    mp, miss = match(r, m)
    r["dist_code"] = [mp.get((s, d)) for s, d in zip(r.state_name, r.district_name)]
    r = r.dropna(subset=["dist_code"]); r["dist_code"] = r.dist_code.astype(int)
    g = r.groupby(["dist_code", "year"])[["area", "production"]].sum().reset_index()
    g = g[g.area > 0]
    g["area_kha"], g["prod_kt"] = g.area / 1000, g.production / 1000
    g["yield_kgha"] = 1000 * g.production / g.area

    # agreement on overlap and per-district harmonisation (2005-2015)
    j = ic[["dist_code", "year", "yield_kgha"]].merge(g[["dist_code", "year", "yield_kgha"]], on=["dist_code", "year"],
                                                       suffixes=("_ic", "_apy"))
    j = j[(j.yield_kgha_apy > 0) & (j.yield_kgha_ic > 0)]
    j["ratio"] = j.yield_kgha_apy / j.yield_kgha_ic
    win = j[j.year.between(2005, 2015)]
    ratio = win.groupby("dist_code").ratio.median()
    scale = ratio.where((ratio - 1).abs() > 0.10, 1.0)
    check = {"matched_districts": int(g.dist_code.nunique()), "unmatched": miss,
             "overlap_rows": int(len(j)), "median_ratio": round(float(j.ratio.median()), 3),
             "share_within_10pct": round(float(((j.ratio - 1).abs() < 0.10).mean()), 3),
             "spearman_overlap": round(float(j[["yield_kgha_ic", "yield_kgha_apy"]].corr("spearman").iloc[0, 1]), 3),
             "districts_rescaled": int((scale != 1).sum()), "last_year": int(g.year.max())}

    new = g[g.year >= FIRST_NEW_YEAR].copy()
    new = new[new.dist_code.isin(ratio.index)]                 # need an overlap to harmonise
    new["yield_kgha"] = new.yield_kgha / new.dist_code.map(scale)
    meta = ic.drop_duplicates("dist_code").set_index("dist_code")[["state", "district"]]
    new = new.join(meta, on="dist_code")
    last_irr = ic.sort_values("year").groupby("dist_code").irrig_share.last()
    new["irrig_share"] = new.dist_code.map(last_irr)            # irrigation share frozen at last ICRISAT value
    new["source"] = "DES APY"

    base = ic.drop(columns=["ref_kgha", "anomaly_pct", "failure"]).assign(source="ICRISAT")
    df = pd.concat([base, new[[c for c in base.columns if c in new.columns]]], ignore_index=True)
    df = df[(df.area_kha >= S1.MIN_AREA_KHA) & (df.yield_kgha > 0)]
    med = df.groupby("dist_code").yield_kgha.transform("median")
    n_err = int(((df.yield_kgha > S1.HIGH_ERROR * med) & (df.source != "ICRISAT")).sum())
    df = df[df.yield_kgha <= S1.HIGH_ERROR * med]
    df = pd.concat([S1.reference_yield(x) for _, x in df.groupby("dist_code")], ignore_index=True)
    df["anomaly_pct"] = 100 * (df.yield_kgha - df.ref_kgha) / df.ref_kgha
    df["failure"] = (df.anomaly_pct <= S1.FAIL_THRESHOLD).astype("Int64").where(df.anomaly_pct.notna())
    df.to_csv(PROC / "rice_yield_extended.csv", index=False)

    rec = df[(df.year >= FIRST_NEW_YEAR) & df.anomaly_pct.notna()]
    check.update({"new_rows_labelled": int(len(rec)), "new_high_errors_removed": n_err,
                  "failure_rate_by_year": {int(k): round(float(v), 3) for k, v in rec.groupby("year").failure.mean().items()}})
    json.dump(check, open(OUT / "apy_icrisat_check.json", "w"), indent=1)
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
