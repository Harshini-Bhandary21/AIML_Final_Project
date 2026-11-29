# ---- stage 1: build the React app --------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /w
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- stage 2: Python API + built front end (one image, one URL, no CORS) -----------------------
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app
WORKDIR /home/app
COPY requirements.lock ./
RUN pip install -r requirements.lock
COPY --chown=app:app ml ./ml
COPY --chown=app:app api ./api
COPY --chown=app:app data ./data
COPY --chown=app:app --from=web /w/dist ./web/dist
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fs http://localhost:7860/health || exit 1
# one worker: live-training jobs run on a thread pool inside it and the run store is in-process memory
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
