"""Deployment & ethics page data: health, metrics, drift, fairness, model card."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from api.jobs import manager
from api.stats_mw import STATS
from ml import config as C
from ml import data as D
from ml import monitor

router = APIRouter(tags=["ops"])


@router.get("/health")
def health():
    return {"status": "ok", "model_version": D.champion_meta()["version"], "uptime_s": STATS.uptime(), "jobs_active": manager.queue_length()}


@router.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus text format."""
    p50, p95 = STATS.percentiles()
    L = [f"rice_requests_total {STATS.total}", f"rice_errors_total {STATS.errors}", f"rice_latency_ms_p50 {p50:.1f}", f"rice_latency_ms_p95 {p95:.1f}",
         f"rice_jobs_active {manager.queue_length()}", f"rice_runs_stored {len(manager.runs)}", f"rice_uptime_seconds {STATS.uptime()}"]
    return "\n".join(L) + "\n"


@router.get("/api/ops/summary")
def ops_summary():
    p50, p95 = STATS.percentiles()
    meta = D.champion_meta()
    return {"requests": STATS.total, "errors": STATS.errors, "p50_ms": p50, "p95_ms": p95, "uptime_s": STATS.uptime(), "jobs_active": manager.queue_length(),
            "runs": len(manager.runs), "limits": {"job_seconds": C.MAX_JOB_SECONDS, "concurrent_jobs": C.MAX_CONCURRENT_JOBS, "upload_mb": C.MAX_UPLOAD_BYTES // 1024 // 1024},
            "model": {"version": meta["version"], "name": meta["model"], "trained_at": meta["trained_at"], "data_hash": meta["data_hash"], "metrics": meta["metrics"]}}


@router.get("/api/monitor/drift")
def drift(year: int = 2026):
    return monitor.drift(year)


@router.get("/api/monitor/fairness")
def fairness(threshold: float = C.AMBER):
    return monitor.fairness(threshold)
