"""One-time LOCAL step (run with the OLD project's venv: it needs imdlib + shapely + xarray).

Extracts daily district weather for 2016-2026 from the raw IMD grids, using exactly the same grid->district matching
as the training data (crop_yield/src/02_district_weather.py), and writes a small intermediate file that
`build_data.py` merges with the 1990-2015 series.  Raw grids (1 GB) never leave this machine.

Run:  ../crop_yield/.venv/bin/python scripts/extract_recent_weather.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
OLD = APP.parent / "crop_yield"
SRC = OLD / "src"
CACHE = APP / "data" / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)


def load(name: str):
    """Import an old pipeline script by file name (they start with digits, so normal import is impossible)."""
    spec = importlib.util.spec_from_file_location(name, SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    W = load("02_district_weather")
    R = load("08_forecast_recent")
    yt = pd.read_csv(OLD / "data/processed/rice_yield.csv")
    dists = yt[["dist_code", "state", "district"]].drop_duplicates("dist_code")
    matched = [x for x in W.match(dists, W.load_polygons()) if x[3] is not None]
    codes = np.array([x[0] for x in matched])
    old = np.load(OLD / "data/processed/district_daily_weather.npz")
    assert (codes == old["dist_code"]).all(), "district order differs from the training weather file"
    series, dates = R.recent_weather(matched)  # rain/tmax/tmin for 2016-01-01 .. 2026-10-31
    np.savez_compressed(CACHE / "recent_weather.npz", dist_code=codes, dates=dates.values.astype("datetime64[D]"),
                        rain=series["rain"], tmax=series["tmax"], tmin=series["tmin"])
    print("recent weather:", series["rain"].shape, dates.min(), dates.max())

    # simplified district / state outlines for the map (plain GeoJSON, rounded coordinates)
    import json
    def feat(geom, props, tol):
        g = geom.simplify(tol, preserve_topology=True)
        gj = json.loads(json.dumps(g.__geo_interface__))
        def rnd(c):
            return [round(c[0], 3), round(c[1], 3)] if isinstance(c[0], (int, float)) else [rnd(x) for x in c]
        gj["coordinates"] = rnd(gj["coordinates"])
        return {"type": "Feature", "properties": props, "geometry": gj}
    feats = [feat(x[6], {"dist_code": int(x[0]), "name": x[2].split(" / ")[-1].strip(), "state": x[1],
                         "lon": round(x[6].centroid.x, 3), "lat": round(x[6].centroid.y, 3)}, 0.02) for x in matched]
    json.dump({"type": "FeatureCollection", "features": feats}, open(APP / "data" / "districts.geojson", "w"),
              separators=(",", ":"))
    from shapely.geometry import shape
    adm1 = json.load(open(OLD / "data/raw/boundaries/geoBoundaries-IND-ADM1.geojson"))["features"]
    sf = [feat(shape(f["geometry"]), {"name": f["properties"]["shapeName"]}, 0.05) for f in adm1]
    json.dump({"type": "FeatureCollection", "features": sf}, open(APP / "data" / "states.geojson", "w"),
              separators=(",", ":"))
    print("geojson written")


if __name__ == "__main__":
    main()
