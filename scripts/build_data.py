"""One-time LOCAL step: turn the old project's artefacts into the small files the live app ships with.

Outputs in app/data/ (everything is small enough for a free host; raw data stays out of git):
  panel.parquet        district x year table: labels + all features (1990-2026), float32, zstd
  weather_season.npz   daily rain/tmax/tmin for 15 May - 30 Nov, every year 1990-2026, float16
                       (needed to recompute stage features for any sowing date)
  champion.joblib      final failure classifier (RF) + severity regressor, trained on labelled years <= 2022
  champion.json        features, thresholds, metrics, version, data hash
  predictions_holdout.parquet  forward-chaining predictions for 2005-2022 (used by Evaluate / fairness pages)

Run (after extract_recent_weather.py):  .venv/bin/python scripts/build_data.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
OLD = APP / "pipeline"        # outputs of the data pipeline (see pipeline/README.md)
DATA = APP / "data"
sys.path.insert(0, str(APP))

from ml import config as C  # noqa: E402

SEASON_START = (5, 15)  # window stored per year: 15 May ... 30 Nov  (200 days)
N_DAYS = 200


def build_panel() -> pd.DataFrame:
    """Re-use the finished v2 panel (all features, 1990-2026) and slim it down."""
    P, _groups = pd.read_pickle(OLD / "outputs/v2_panel.pkl")
    P["district"] = P["district"].astype(str).str.split(" / ").str[-1].str.strip()
    num = P.select_dtypes("number").columns.difference(["dist_code", "year", "zone"])
    P[num] = P[num].astype("float32")
    P["dist_code"] = P["dist_code"].astype("int32")
    P["year"] = P["year"].astype("int16")
    P = P.sort_values(["year", "dist_code"]).reset_index(drop=True)
    P.to_parquet(DATA / "panel.parquet", compression="zstd", index=False)
    print("panel", P.shape, f"{(DATA / 'panel.parquet').stat().st_size / 1e6:.1f} MB")
    return P


def build_weather(P: pd.DataFrame) -> None:
    """Stack 1990-2015 (training file) and 2016-2026 (extracted) into one (district, year, day) store."""
    old = np.load(OLD / "data/processed/district_daily_weather.npz")
    new = np.load(DATA / "_cache/recent_weather.npz")
    codes = old["dist_code"]
    assert (codes == new["dist_code"]).all()
    years = list(range(1990, 2027))
    out = {v: np.full((len(codes), len(years), N_DAYS), np.nan, dtype="float32") for v in ("rain", "tmax", "tmin")}
    for src in (old, new):
        dates = pd.DatetimeIndex(src["dates"])
        for yi, y in enumerate(years):
            start = pd.Timestamp(y, *SEASON_START)
            sel = (dates >= start) & (dates < start + pd.Timedelta(days=N_DAYS))
            if not sel.any():
                continue
            pos = (dates[sel] - start).days.values
            for v in out:
                out[v][:, yi, pos] = src[v][:, sel]
    lat = old["lat"]
    np.savez_compressed(DATA / "weather_season.npz", dist_code=codes, years=np.array(years), lat=lat,
                        **{k: v.astype("float16") for k, v in out.items()})
    print("weather", out["rain"].shape, f"{(DATA / 'weather_season.npz').stat().st_size / 1e6:.1f} MB",
          "nan share 2026:", float(np.isnan(out["rain"][:, -1]).mean().round(3)))


def build_champion(P: pd.DataFrame) -> None:
    """Train the final models exactly like the finished project (RF, leaf=10, max_features=0.2; 79 features)."""
    from ml.models import build_model  # local import: needs the registry
    cfg = json.load(open(OLD / "outputs/final_model_v2.json"))
    feats = cfg["features"]
    lab = P[P.failure.notna() & (P.year <= 2022)]
    t0 = time.time()
    clf = build_model("rf_clf", {"n_estimators": 500, "min_samples_leaf": 10, "max_features": 0.2}, seed=42)
    clf.fit(lab[feats], lab.failure.astype(int))
    # severity model: how bad is the yield drop IF the season fails (used for the rupee estimate)
    bad = lab[lab.failure == 1]
    sev = build_model("rf_reg", {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.33}, seed=42)
    sev.fit(bad[feats], bad.anomaly_pct)
    joblib.dump({"clf": clf, "sev": sev}, DATA / "champion.joblib", compress=3)
    print(f"champion trained in {time.time() - t0:.0f}s, {(DATA / 'champion.joblib').stat().st_size / 1e6:.1f} MB")

    # forward-chaining predictions 2005-2022 (train on years < t) -> honest, leakage-free test scores
    preds = []
    for t in range(2005, 2023):
        tr = P[P.failure.notna() & (P.year < t)]
        te = P[(P.year == t) & P.failure.notna()]
        m = build_model("rf_clf", {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.2}, seed=42)
        m.fit(tr[feats], tr.failure.astype(int))
        preds.append(pd.DataFrame({"dist_code": te.dist_code.values, "year": t, "p": m.predict_proba(te[feats])[:, 1],
                                   "failure": te.failure.astype(int).values, "state": te.state.values,
                                   "irrig_lag": te.irrig_lag.values}))
        print("forward-chain", t, flush=True)
    pr = pd.concat(preds, ignore_index=True)
    pr.to_parquet(DATA / "predictions_holdout.parquet", compression="zstd", index=False)

    from sklearn.metrics import average_precision_score, roc_auc_score
    dev, hold = pr[pr.year <= 2015], pr[pr.year >= 2016]
    metrics = {k: {"ROC-AUC": float(roc_auc_score(d.failure, d.p)), "PR-AUC": float(average_precision_score(d.failure, d.p)),
                   "base_rate": float(d.failure.mean()), "n": int(len(d))}
               for k, d in (("dev_2005_2015", dev), ("holdout_2016_2022", hold))}
    digest = hashlib.sha256((DATA / "panel.parquet").read_bytes()).hexdigest()[:12]
    meta = {"version": time.strftime("%Y.%m.%d"), "model": "RandomForest (leaf=10, max_features=0.2, 500 trees)",
            "features": feats, "thresholds": {"amber": C.AMBER, "red": C.RED}, "metrics": metrics,
            "trained_years": [int(lab.year.min()), int(lab.year.max())], "data_hash": digest,
            "trained_at": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(meta, open(DATA / "champion.json", "w"), indent=1)
    print(json.dumps(metrics, indent=1))


def main() -> None:
    DATA.mkdir(exist_ok=True)
    P = build_panel()
    build_weather(P)
    build_champion(P)
    total = sum(f.stat().st_size for f in DATA.glob("*") if f.is_file()) / 1e6
    print(f"app/data total: {total:.1f} MB")


if __name__ == "__main__":
    main()
