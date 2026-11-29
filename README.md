# Rice Crop-Failure Early Warning

Live machine-learning web app that forecasts kharif rice crop failure for Indian districts, built for the AIML practical exam (MIT Academy of Engineering, course 2304322L).

- `app/` — the web app (FastAPI + React), data, tests, Colab notebook. Start with `app/README.md`.
- `crop_yield/src/` — the original data and modelling pipeline that produced the data in `app/data/`.

Quick start:

```bash
cd app
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
cd web && npm ci && npm run build && cd ..
.venv/bin/uvicorn api.main:app --port 8000   # open http://localhost:8000
```
