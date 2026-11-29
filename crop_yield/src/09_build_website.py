"""Step 9: build the presentation website (website/). Writes website/data.js from the pipeline outputs
(every number on the site comes from outputs/*.csv) and simplified SVG district paths for the risk map.
Open website/index.html in any browser; it works offline."""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, PROC, WEB = ROOT / "outputs", ROOT / "data/processed", ROOT / "website"


def mod(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


W, EX = mod("02_district_weather"), mod("06_explain")


def svg_paths(polys, w=600):
    """Equirectangular projection scaled by cos(mean latitude); returns (paths by key, width, height)."""
    lon0, lon1, lat0, lat1 = 68.0, 97.6, 6.5, 37.2
    k = np.cos(np.deg2rad((lat0 + lat1) / 2))
    sx = w / ((lon1 - lon0) * k); h = (lat1 - lat0) * sx
    def proj(x, y): return ((x - lon0) * k * sx, (lat1 - y) * sx)
    out = {}
    for key, geom in polys.items():
        g = geom.simplify(0.03, preserve_topology=True)
        parts = []
        for p in getattr(g, "geoms", [g]):
            if p.is_empty or p.area < 1e-4: continue
            pts = [proj(x, y) for x, y in p.exterior.coords]
            parts.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z")
        if parts: out[key] = "".join(parts)
    return out, w, round(h, 1)


def main():
    WEB.mkdir(exist_ok=True); (WEB / "assets").mkdir(exist_ok=True)
    for f in ["fig_shap_dependence.png", "fig_zones_pca.png", "fig_pr_curve.png"]:
        shutil.copy(OUT / f, WEB / "assets" / f)

    rd = lambda df: json.loads(df.round(4).to_json(orient="records"))
    clf = pd.read_csv(OUT / "table_classification.csv")
    reg = pd.read_csv(OUT / "table_regression.csv")
    abl = pd.read_csv(OUT / "table_ablation.csv")
    lv = pd.read_csv(OUT / "table_advisory_levels.csv")
    by = pd.read_csv(OUT / "table_by_year.csv")
    fy = pd.read_csv(OUT / "table_forecast_by_year.csv")
    live = pd.read_csv(OUT / "table_live_validation.csv", index_col=0)["value"].to_dict()
    val = json.load(open(OUT / "data_validation.json"))
    shap = pd.read_csv(OUT / "shap_importance.csv", index_col=0)
    shap = shap[~shap.index.str.startswith("zone_")].head(10)
    rules = pd.read_csv(OUT / "apriori_rules.csv").head(6)
    zones = pd.read_csv(OUT / "zones_summary.csv")
    adv15 = pd.read_csv(OUT / "advisory_2015.csv").head(8)
    fc = pd.read_csv(OUT / "forecast_2016_2026.csv")
    yt = pd.read_csv(PROC / "rice_yield.csv")
    lab = yt.dropna(subset=["anomaly_pct"])
    tree = (OUT / "decision_tree_rules.txt").read_text()

    # district polygons for the map (all India districts as background, rice districts coloured)
    dists = yt[["dist_code", "state", "district"]].drop_duplicates("dist_code")
    matched = [x for x in W.match(dists, W.load_polygons()) if x[3] is not None]
    rice_paths, mw, mh = svg_paths({int(x[0]): x[6] for x in matched})
    allp = W.load_polygons()
    bg_paths, _, _ = svg_paths({i: p["geom"] for i, p in enumerate(allp)})
    name_of = {int(r.dist_code): (r.district.split(" / ")[-1].strip(), r.state) for r in dists.itertuples()}
    fc["district_short"] = fc.district.str.split(" / ").str[-1].str.strip()
    code_of = {(n, s): c for c, (n, s) in name_of.items()}
    fc["code"] = [code_of.get((d, s)) for d, s in zip(fc.district_short, fc.state)]
    risk_by_year = {int(y): {int(c): [r, round(float(p), 3)] for c, r, p in zip(g.code, g.risk, g.p_failure) if c is not None}
                    for y, g in fc.groupby("year")}
    f26 = fc[fc.year == 2026]
    districts26 = [{"code": int(r.code) if r.code is not None else None, "district": r.district_short, "state": r.state,
                    "risk": r.risk, "p": round(float(r.p_failure), 3), "heat": int(r.mid_heat_days),
                    "dry": int(r.mid_dry_spell), "spei": round(float(r.cum_mid_spei), 2), "reasons": r.top_reasons}
                   for r in f26.itertuples()]

    data = {
        "meta": {"districts": int(val["districts"]), "states": int(dists.state.nunique()), "rain_r": round(val["rain_r"], 2),
                 "rain_n": int(val["n"]), "labelled": int(len(lab)), "base_rate": round(float(lab.failure.mean()), 3),
                 "test_rows": int(lab.year.between(2005, 2015).sum()), "years": [int(yt.year.min()), int(yt.year.max())]},
        "classification": rd(clf), "regression": rd(reg), "ablation": rd(abl), "levels": rd(lv), "by_year": rd(by),
        "forecast_by_year": rd(fy), "live": {k: round(float(v), 3) for k, v in live.items()},
        "shap": [{"driver": EX.nice(i), "v": round(float(v), 3)} for i, v in shap.mean_abs_shap.items()],
        "rules": rd(rules), "zones": rd(zones), "adv2015": rd(adv15), "tree": tree,
        "districts2026": districts26, "risk_by_year": risk_by_year,
        "map": {"w": mw, "h": mh, "rice": rice_paths, "bg": list(bg_paths.values()),
                "names": {c: [n, s] for c, (n, s) in name_of.items()}},
    }
    (WEB / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("website data:", round((WEB / "data.js").stat().st_size / 1e6, 2), "MB;", len(rice_paths), "rice districts on map")


if __name__ == "__main__":
    main()
