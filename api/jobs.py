"""Job manager: at most N concurrent trainings, queue the rest, stream progress over SSE, cache identical configs.

State is in memory (stateless API instances can be replicated; sessions are 24h).  Finished runs keep their fitted
model so Evaluate / Explain pages can use them; only the newest MAX_RUNS are kept to bound memory on a free host.
"""
from __future__ import annotations

import hashlib
import os
import json
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from ml import config as C

MAX_RUNS = int(os.environ.get("MAX_RUNS", 60))      # raise for load tests; each run keeps its fitted model in memory
TTL = 24 * 3600


class Job:
    def __init__(self, kind: str, label: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.label = kind, label
        self.status = "queued"          # queued | running | done | error
        self.events: list[dict] = []
        self.result: Any = None
        self.error: str | None = None
        self.created = time.time()
        self.run_id: str | None = None

    def emit(self, type_: str, data: dict) -> None:
        self.events.append({"type": type_, "data": data, "t": round(time.time() - self.created, 2)})

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "label": self.label, "status": self.status, "error": self.error,
                "run_id": self.run_id, "result": self.result if self.status == "done" else None, "events": len(self.events)}


class Manager:
    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=C.MAX_CONCURRENT_JOBS)
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.runs: OrderedDict[str, dict] = OrderedDict()      # run_id -> run (with private model/frame)
        self.cache: dict[str, str] = {}                        # config hash -> run_id
        self.lock = threading.Lock()
        self.counter = 0

    # -- runs -------------------------------------------------------------------------------------
    def add_run(self, run: dict, cfg_hash: str | None = None) -> str:
        with self.lock:
            self.counter += 1
            rid = f"run{self.counter}"
            run["id"] = rid
            run["created"] = time.time()
            self.runs[rid] = run
            self.prune()
            if cfg_hash:
                self.cache[cfg_hash] = rid
            while len(self.runs) > MAX_RUNS:                         # evict the oldest run that is not pinned
                old = next((r for r, v in self.runs.items() if not v.get("pinned")), None)
                if old is None:
                    break
                self.runs.pop(old)
                self.cache = {k: v for k, v in self.cache.items() if v != old}
        return rid

    def get_run(self, rid: str) -> dict | None:
        return self.runs.get(rid)

    @staticmethod
    def hash(cfg: dict) -> str:
        return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]

    # -- jobs -------------------------------------------------------------------------------------
    def submit(self, kind: str, label: str, fn: Callable[[Job], Any], cfg_hash: str | None = None) -> Job:
        job = Job(kind, label)
        with self.lock:
            self.jobs[job.id] = job
            while len(self.jobs) > 200:
                self.jobs.popitem(last=False)
        if cfg_hash and cfg_hash in self.cache and self.cache[cfg_hash] in self.runs:    # identical config -> instant
            rid = self.cache[cfg_hash]
            job.run_id, job.status, job.result = rid, "done", self.runs[rid]["summary"]
            job.emit("status", {"msg": "served from cache (identical configuration was trained already)"})
            job.emit("done", {"run_id": rid, "cached": True})
            return job

        def work() -> None:
            job.status = "running"
            job.emit("status", {"msg": "started"})
            try:
                out = fn(job)
                job.result = out
                job.status = "done"
                job.emit("done", {"run_id": job.run_id})
            except Exception as e:                                          # surface a friendly message to the UI
                job.status, job.error = "error", f"{type(e).__name__}: {e}"
                job.emit("error", {"msg": job.error})
                traceback.print_exc()
        job.emit("status", {"msg": f"queued (jobs ahead: {self.queue_length()})"})
        self.pool.submit(work)
        return job

    def queue_length(self) -> int:
        return sum(j.status in ("queued", "running") for j in self.jobs.values())

    def prune(self) -> None:
        """Drop runs older than 24 h (the champion is pinned)."""
        cutoff = time.time() - TTL
        for rid in [r for r, v in self.runs.items() if v.get("created", 0) < cutoff and not v.get("pinned")]:
            self.runs.pop(rid, None)
        self.cache = {k: v for k, v in self.cache.items() if v in self.runs}


manager = Manager()
