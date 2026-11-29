"""Step 2: match ICRISAT districts to boundary polygons and extract daily district weather from IMD grids.

Rain (0.25 deg): mean of grid cells whose centre lies inside the district polygon (nearest cell if none).
Tmax/Tmin (1 deg): mean of valid cells within the polygon buffered by 0.5 deg (nearest valid cell if none).
Output: data/processed/district_daily_weather.npz, data/processed/district_match.csv
"""
import difflib
import json
import re
from pathlib import Path

import imdlib as imd
import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
Y0, Y1 = 1990, 2015

STATE_ALIAS = {"orissa": "odisha", "uttaranchal": "uttarakhand"}
# ICRISAT district name -> geoBoundaries district name (renamed / respelled / split districts, checked by hand)
DIST_ALIAS = {
    "S.P.S. Nellore": "Sri Potti Sriramulu Nellore", "Chengalpattu MGR / Kancheepuram": "Kancheepuram",
    "South Arcot / Cuddalore": "Cuddalore", "North Arcot / Vellore": "Vellore", "Periyar (Erode)": "Erode",
    "Virudhunagar / Kamarajar": "Virudhunagar", "Sivagangai / Pasumpon": "Sivaganga",
    "Chidambanar / Toothukudi": "Thoothukkudi", "Yeotmal": "Yavatmal", "North Cachar Hil": "Dima Hasao",
    "Balasore": "Baleshwar", "Phulbani ( Kandhamal )": "Kandhamal", "Sonepur": "Subarnapur",
    "24-Paraganas South": "South Twenty Four Parganas", "24-Paraganas North": "North Twenty Four Parganas",
    "Burdwan": "Barddhaman", "Cooch Behar": "Koch Bihar", "East Midnapore / Purba Midnapore": "Purba Medinipur",
    "West Midnapore": "Paschim Medinipur", "Santhal Paragana / Dumka": "Dumka", "Devghar / Deogarh": "Deoghar",
    "Singhbhum East": "Purbi Singhbhum", "Singhbhum West": "Pashchimi Singhbhum", "Bhabhua / Kaimur": "Kaimur (Bhabua)",
    "Gadva / Garhwa": "Garhwa", "Khodrama / Koderma": "Kodarma", "Pakund / Pakur": "Pakur", "Dahod": "Dohad",
    "S.B.S Nagar": "Shahid Bhagat Singh Nagar", "Shri Mukatsar Sahib": "Muktsar",
    "Kushi Nagar / Padrauna": "Kushinagar", "G.B.Nagar": "Gautam Buddha Nagar", "Hathras": "Mahamaya Nagar",
    "Amroha/J.B.Fulenagar": "Jyotiba Phule Nagar", "Dantewara": "Dakshin Bastar Dantewada",
    "Janjgir": "Janjgir-Champa", "Sheopur Kalan": "Sheopur", "Kawardha": "Kabeerdham", "Kanker": "Uttar Bastar Kanker",
    "S.A.S Nagar": "Sahibzada Ajit Singh Nagar", "Amethi/C.S.M. Nagar": "Amethi",
    "Champaran (East)": "Purba Champaran", "Champaran (West)": "Pashchim Champaran",
    "Karbi Anglong": "Karbi Anglong West", "Santh Ravi Das Nagar / Bhadoi": "Sant Ravidas Nagar (Bhadohi)",
    "Kasganj/Khansi Ram Nagar": "Kanshiram Nagar",
}


def norm(s: str) -> str:
    s = s.lower().replace("&", "and")
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"\b(district|dist|rural|urban)\b", "", s)
    s = re.sub(r"[^a-z]", "", s)
    for a, b in (("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v"), ("sh", "s"), ("th", "t"),
                 ("dh", "d"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("ph", "p"), ("y", "i")):
        s = s.replace(a, b)
    return s


def load_polygons():
    adm2 = json.load(open(RAW / "boundaries/geoBoundaries-IND-ADM2.geojson"))["features"]
    adm1 = json.load(open(RAW / "boundaries/geoBoundaries-IND-ADM1.geojson"))["features"]
    states = [(f["properties"]["shapeName"], shape(f["geometry"])) for f in adm1]
    rows = []
    for f in adm2:
        geom = shape(f["geometry"])
        pt = geom.representative_point()
        st = next((n for n, g in states if g.contains(pt)), None)
        if st is None:  # fall back to nearest state polygon
            st = min(states, key=lambda s: s[1].distance(pt))[0]
        rows.append({"poly_name": f["properties"]["shapeName"], "poly_state": st, "geom": geom})
    return rows


def match(dists: pd.DataFrame, polys):
    out = []
    for r in dists.itertuples():
        st = STATE_ALIAS.get(r.state.lower(), r.state.lower())
        cands = [p for p in polys if norm(p["poly_state"]) == norm(st)]
        if st == "telangana":   # Telangana districts may sit under Andhra Pradesh in older files and vice versa
            cands += [p for p in polys if norm(p["poly_state"]) == norm("andhra pradesh")]
        if st == "andhra pradesh":
            cands += [p for p in polys if norm(p["poly_state"]) == norm("telangana")]
        names = {norm(p["poly_name"]): p for p in cands}
        if r.district in DIST_ALIAS:
            key = norm(DIST_ALIAS[r.district])
            best = [key] if key in names else []
        else:
            key = norm(r.district)
            best = difflib.get_close_matches(key, list(names), n=1, cutoff=0.75)
        if best:
            p = names[best[0]]
            score = difflib.SequenceMatcher(None, key, best[0]).ratio()
            out.append((r.dist_code, r.state, r.district, p["poly_name"], p["poly_state"], round(score, 2), p["geom"]))
        else:
            out.append((r.dist_code, r.state, r.district, None, None, 0.0, None))
    return out


def grid_index(geom, lats, lons, valid, buffer=0.0):
    g = geom.buffer(buffer) if buffer else geom
    minx, miny, maxx, maxy = g.bounds
    idx = [(i, j) for i, la in enumerate(lats) if miny <= la <= maxy
           for j, lo in enumerate(lons) if minx <= lo <= maxx and valid[i, j] and g.contains(Point(lo, la))]
    if not idx:
        c = geom.centroid
        vi, vj = np.where(valid)
        k = np.argmin((lats[vi] - c.y) ** 2 + (lons[vj] - c.x) ** 2)
        idx = [(vi[k], vj[k])]
    return idx


def extract(var, matched, buffer):
    ds = imd.open_data(var, Y0, Y1, fn_format="yearwise", file_dir=str(RAW / "imd")).get_xarray()
    da = ds[var]
    arr = da.values.astype("float32")                # (time, lat, lon)
    arr[(arr < -90) | (arr > 900)] = np.nan          # IMD missing-value codes
    lats, lons = da.lat.values, da.lon.values
    valid = np.isfinite(arr).mean(axis=0) > 0.9
    out = np.full((len(matched), arr.shape[0]), np.nan, dtype="float32")
    for k, m in enumerate(matched):
        idx = grid_index(m[6], lats, lons, valid, buffer)
        ii, jj = zip(*idx)
        out[k] = np.nanmean(arr[:, list(ii), list(jj)], axis=1)
    return out, pd.to_datetime(da.time.values)


def main():
    yt = pd.read_csv(PROC / "rice_yield.csv")
    dists = yt[["dist_code", "state", "district"]].drop_duplicates("dist_code")
    polys = load_polygons()
    m = match(dists, polys)
    mdf = pd.DataFrame([x[:6] for x in m], columns=["dist_code", "state", "district", "poly_name", "poly_state", "score"])
    mdf.to_csv(PROC / "district_match.csv", index=False)
    bad = mdf[mdf.poly_name.isna()]
    print(f"matched {len(mdf) - len(bad)}/{len(mdf)} districts; low-score (<0.9): {(mdf.score.between(0.01, 0.9)).sum()}")
    if len(bad):
        print("UNMATCHED:\n", bad[["state", "district"]].to_string())
    matched = [x for x in m if x[3] is not None]
    rain, dates = extract("rain", matched, 0.0)
    tmax, _ = extract("tmax", matched, 0.5)
    tmin, _ = extract("tmin", matched, 0.5)
    lat = np.array([x[6].centroid.y for x in matched], dtype="float32")
    np.savez_compressed(PROC / "district_daily_weather.npz", dist_code=np.array([x[0] for x in matched]),
                        dates=dates.values.astype("datetime64[D]"), lat=lat, rain=rain, tmax=tmax, tmin=tmin)
    print("saved daily weather:", rain.shape, "nan share rain/tmax/tmin:",
          [round(float(np.isnan(a).mean()), 4) for a in (rain, tmax, tmin)])


if __name__ == "__main__":
    main()
