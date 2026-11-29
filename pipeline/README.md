# Data pipeline

Builds the dataset, features and champion-model settings that the web app ships with (`../data/`).
Run it from this folder. It needs about 1 GB of raw IMD weather data, which is not in the repo.
Base paper: Thulasi et al., *Machine Learning Framework for Crop Yield Prediction under Climate Variability*,
IEEE ETAACT 2026 (DOI 10.1109/ETAACT69135.2026.11541517).

Pipeline outputs are not committed (`data/`, `outputs/`). After running it, build the app data with
`scripts/extract_recent_weather.py` and `scripts/build_data.py` from the repo root.

## Run

```bash
python3 -m venv .venv && ./.venv/bin/pip install imdlib pandas numpy xarray xlrd scikit-learn xgboost matplotlib scipy shapely mlxtend lightgbm optuna imbalanced-learn
# put the ICRISAT Mendeley file (DOI 10.17632/ywp3y5j9vv.1) under data/raw/icrisat/<any folder>/*.xls
./.venv/bin/python src/00_download.py          # IMD daily rain/tmax/tmin 1990-2015 + district boundaries
./.venv/bin/python src/01_build_yield_table.py # yield, past-only trend, anomaly, failure label
./.venv/bin/python src/02_district_weather.py  # district matching + daily district weather
./.venv/bin/python src/03_features.py          # stage-wise stress features + SPEI
./.venv/bin/python src/04_zones.py             # agro-climatic zones (K-means / Ward / DBSCAN, PCA)
./.venv/bin/python src/05_models.py            # regression + classifier ladders, forward-chaining, ablation
./.venv/bin/python src/06_explain.py           # SHAP, decision-tree rules, Apriori, advisory
./.venv/bin/python src/05b_improved_model.py   # improved mid-season model (+history, weather anomalies, state context)
./.venv/bin/python src/00c_recent_weather.py   # IMD 2016-2025 archive + 2026 real-time (live forecast)
./.venv/bin/python src/01b_recent_yields.py    # DES APY district rice yields 2016-2022 (data/raw/apy/) -> recent labels
./.venv/bin/python src/08_forecast_recent.py    # 2016-2026 district risk forecast + 2026 map
./.venv/bin/python src/05c_diagnose.py         # round 2: where the errors come from (by year, state, zone, irrigation)
./.venv/bin/python src/05d_improve_v2.py       # round 2: features/models/tuning chosen on 2000-2004 validation (~1 h; --quick for 1 seed)
./.venv/bin/python src/05e_final_v2.py         # round 2: final 5-seed test, bootstrap CIs, 2016-2022 holdout
./.venv/bin/python src/05f_notes.py            # round 2: outputs/IMPROVEMENT_NOTES.md
./.venv/bin/python src/08b_forecast_improved.py # improved model on 2016-2026; 2016-2022 scored on DES yields
```

## Data
| Data | Source | Licence |
|---|---|---|
| District rice area/production/yield, irrigation, 1990–2015 | ICRISAT DLD (Mendeley copy, DOI 10.17632/ywp3y5j9vv.1) | CC BY 4.0 |
| Daily rainfall 0.25°, Tmax/Tmin 1° | IMD Pune gridded data via `imdlib` | IMD terms |
| District rice yields 2016–2022 | DES Crop-wise APY (via India Data Portal) | Govt. of India open data |
| District / state boundaries (2021) | geoBoundaries IND ADM2 / ADM1 | ODbL 1.0 |

