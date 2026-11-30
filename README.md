---
title: Rice Failure Early Warning
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Live ML early warning of kharif rice crop failure in Indian districts
---

# Rice Crop-Failure Early Warning — a live ML web app

AIML practical (MIT Academy of Engineering, course 2304322L). District-level early warning of kharif **rice crop failure**
in India from growth-stage weather stress, with every ML workflow stage (A → I) computed live on the server.

* **Problem:** predict, by mid-September, whether a district's rice yield will fall below 80 % of its reference yield
  (the PMFBY indemnity rule), and show Red / Amber / Green advice with reasons, actions and ₹ at risk.
* **Data:** ICRISAT district yields (1990-2015) + DES APY (2016-2022) + IMD daily rain / temperature (to 31 Oct 2026).
* **Champion:** Random Forest, 79 features. Unseen 2016-2022 holdout ROC-AUC ≈ 0.73; dev test 2005-2015 ROC-AUC ≈ 0.81.
  Numbers are recomputed by `scripts/build_data.py`, never hard-coded.

## Folders
```
api/        FastAPI app: routes, job queue, middleware
ml/         model code shared by the API and the notebook (features, CV, training, evaluation, graphs)
web/        React front end
data/       small files the app ships with (data/tables = rice CSV extracts)
pipeline/   data collection and feature building (scripts only)
scripts/    one-off build scripts (data export, notebook)
notebooks/  Colab notebook, stages A to I
tests/      leakage, feature and API tests
docs/        viva notes, proposal and research-paper PDFs
```

## Pages = rubric
| Page | Rubric item |
|---|---|
| Dataset | A data collection, attribute dictionary (live) |
| Statistics | B descriptive statistics, 17 measures + generated inferences |
| Explore | C 7 chart types + BI export (Looker Studio / Power BI) |
| Prepare | D cleaning toggles, model-based imputation, PCA, clustering |
| Split & CV | E six split / CV strategies, compared |
| Classification | F 13 classifiers, grid / random / Optuna tuning, algorithm-specific graphs, all-model ROC/PR comparison, maths |
| Regression | F 13 regressors with the same tools (predicted-vs-actual, residuals, rounds/trees curves) |
| Evaluate | G confusion matrix with threshold slider, ROC / PR / calibration, bootstrap CIs, model comparison, SHAP |
| Predict | user inputs: district, sowing date, variety, irrigation, area, price; what-if weather; national scenario; decision controls; batch CSV; feedback |
| Deploy & Ethics | H live health / metrics, drift (PSI), fairness audit, model card |

## Run locally
```bash
cd app
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
cd web && npm ci && npm run build && cd ..
.venv/bin/uvicorn api.main:app --port 8000      # open http://localhost:8000
```
Dev with hot reload: `uvicorn api.main:app --reload` and `cd web && npm run dev` (proxies /api to :8000).

## Rebuild the data (local only, needs ~1 GB of raw IMD data)
```bash
# 1. data pipeline (see pipeline/README.md), then:
pipeline/.venv/bin/python scripts/extract_recent_weather.py
.venv/bin/python scripts/build_data.py
```

## Deploy free on Hugging Face Spaces
Create a Space with the **Docker** SDK and push this folder (`git push` to the Space repo). The image is multi-stage
(Node build → Python 3.13), runs as a non-root user on port 7860 and ships ~31 MB of data.

## Tests
`.venv/bin/pytest -q tests`
