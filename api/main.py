"""FastAPI entry point: JSON API + the built React app served from the same container (one URL, no CORS)."""
from __future__ import annotations

import math
import os
import threading
from collections import defaultdict, deque
import time
import warnings
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routers import data, lab, ops, predict
from api.stats_mw import STATS

warnings.filterwarnings("ignore")
APP_DIR = Path(__file__).resolve().parents[1]
WEB = APP_DIR / "web" / "dist"

def _clean(o):
    """Replace NaN / Inf (not valid JSON) with null, recursively, and numpy scalars with Python numbers."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    return o


class SafeJSON(JSONResponse):
    def render(self, content) -> bytes:
        return super().render(_clean(content))


app = FastAPI(title="Rice Crop-Failure Early Warning", version="1.0", default_response_class=SafeJSON)
app.add_middleware(GZipMiddleware, minimum_size=1000)

HEAVY = ("/api/train", "/api/cv/compare")          # training endpoints: 12 requests / minute / IP
hits: dict[str, deque] = defaultdict(deque)


def too_many(ip: str, heavy: bool) -> bool:
    """Sliding one-minute window per IP (in memory, enough for one container)."""
    if os.environ.get("NO_RATE_LIMIT"):                    # switched off for load tests
        return False
    q, limit, now = hits[ip + ("h" if heavy else "")], 12 if heavy else 600, time.time()
    while q and now - q[0] > 60:
        q.popleft()
    q.append(now)
    return len(q) > limit


@app.middleware("http")
async def instrument(request: Request, call_next):
    """Security headers + latency / error accounting + simple per-IP limit on the expensive endpoints."""
    t0 = time.time()
    path = request.url.path
    if path.startswith("/api") and too_many(request.client.host if request.client else "?", request.method == "POST" and path in HEAVY):
        return JSONResponse({"detail": "Too many requests. Please wait a minute."}, status_code=429)
    try:
        resp = await call_next(request)
    except Exception:
        STATS.errors += 1
        raise
    if request.url.path.startswith("/api"):
        STATS.total += 1
        STATS.lat.append((time.time() - t0) * 1000)
        if resp.status_code >= 500:
            STATS.errors += 1
    resp.headers.update({"X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin", "X-Frame-Options": "SAMEORIGIN",
                         "Permissions-Policy": "geolocation=(self)"})
    return resp


for r in (data.router, lab.router, predict.router, ops.router):
    app.include_router(r)

@app.on_event("startup")
def warm() -> None:
    """Self-test + warm caches so the first click in a demo is instant (also proves the model loads)."""
    from ml import advisory, data as D, features as F
    D.panel(); D.champion_meta(); advisory.champion(); F.store(); F.spei_params()
    lab.champion_run()
    if not os.environ.get("NO_SEED"):
        threading.Thread(target=lab.seed_presets, daemon=True).start()      # pre-train the standard algorithms in the background


if WEB.exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = WEB / path
        return FileResponse(f if path and f.is_file() else WEB / "index.html")
