"""Prepare (D), Split & CV (E), Train Lab (F) and Evaluate (G) endpoints."""
from __future__ import annotations

import asyncio
import json
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sklearn.metrics import average_precision_score, roc_auc_score

from api.jobs import Job, manager
from api.mathdocs import MATH
from ml import config as C
from ml import cv as CV
from ml import data as D
from ml import evaluate as E
from ml import explain as X
from ml import prep as PR
from ml import train as T
from ml.models import REGISTRY, catalogue

router = APIRouter(prefix="/api", tags=["lab"])


# ---------------------------------------------------------------------------------------- catalogue
@router.get("/models")
def models():
    return {"models": catalogue(), "feature_groups": {k: {"n": len(v), "cols": v[:60]} for k, v in D.feature_groups().items()},
            "default_features": len(D.default_features()), "math": MATH, "strategies": CV.STRATEGIES}


def clean_params(model: str, params: dict) -> dict:
    """Clamp user-supplied hyper-parameters to the registry's bounds (never trust the client)."""
    out = {}
    for spec in REGISTRY[model]["params"]:
        v = params.get(spec["name"], spec["default"])
        if spec["type"] == "cat":
            v = v if v in spec["choices"] else spec["default"]
        else:
            try:
                v = float(np.clip(float(v), spec["min"], spec["max"]))
            except (TypeError, ValueError):
                raise HTTPException(422, f"Parameter {spec['name']} must be a number.")
            v = int(round(v)) if spec["type"] == "int" else v
        out[spec["name"]] = v
    return out


def check_features(groups: list[str]) -> None:
    ok = set(D.feature_groups())
    bad = [g for g in groups if g not in ok]
    if bad:
        raise HTTPException(422, f"unknown feature group(s): {bad}")


# ---------------------------------------------------------------------------------------- prepare
class PrepReq(BaseModel):
    labelled_only: bool = True
    drop_sparse: bool = True
    sparse_threshold: float = Field(0.4, ge=0.05, le=0.95)
    impute: Literal["none", "median", "knn", "iterative"] = "median"
    winsorise: bool = False
    scale: Literal["none", "standard", "robust"] = "none"
    variable: str = "mid_rain"


@router.post("/prep/preview")
def prep_preview(r: PrepReq):
    return PR.preview(r.model_dump())


class PcaReq(BaseModel):
    groups: list[str] = ["pre_stage", "early_stage", "mid_stage"]
    color: Literal["failure"] = "failure"


@router.post("/prep/pca")
def prep_pca(r: PcaReq):
    check_features(r.groups)
    cols = [c for g in r.groups for c in D.feature_groups()[g]]
    if len(cols) < 3:
        raise HTTPException(422, "pick at least 3 features")
    return PR.pca(cols, r.color)


class ClusterReq(BaseModel):
    method: Literal["kmeans", "ward", "dbscan"] = "kmeans"
    k: int = Field(3, ge=2, le=8)
    eps: float = Field(1.0, ge=0.2, le=4.0)
    min_samples: int = Field(5, ge=2, le=30)


@router.post("/prep/cluster")
def prep_cluster(r: ClusterReq):
    return PR.cluster(r.k, r.method, r.eps, r.min_samples)


# ---------------------------------------------------------------------------------------- jobs / SSE
@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    j = manager.jobs.get(job_id)
    if not j:
        raise HTTPException(404, "job not found")
    return j.public()


@router.get("/jobs/{job_id}/stream")
async def job_stream(job_id: str, request: Request):
    """Server-sent events: every progress message / tuning trial, then a final 'done' or 'error'."""
    j = manager.jobs.get(job_id)
    if not j:
        raise HTTPException(404, "job not found")

    async def gen():
        i = 0
        while True:
            if await request.is_disconnected():
                return
            while i < len(j.events):
                yield f"data: {json.dumps(j.events[i])}\n\n"
                i += 1
            if j.status in ("done", "error") and i >= len(j.events):
                return
            await asyncio.sleep(0.25)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------------------- cv compare
class CVReq(BaseModel):
    task: Literal["clf", "reg"] = "clf"
    model: str = "rf_clf"
    params: dict = {}
    feature_groups: list[str] = []
    strategies: list[str] = ["holdout_random", "kfold", "stratified", "group_district", "group_year", "forward"]
    train_end: int = Field(2015, ge=2005, le=2021)
    n_estimators_cap: int = 120


@router.post("/cv/compare")
def cv_compare(r: CVReq):
    if r.model not in REGISTRY or REGISTRY[r.model]["task"] != r.task:
        raise HTTPException(422, "model does not match task")
    check_features(r.feature_groups)
    bad = [s for s in r.strategies if s not in CV.STRATEGIES]
    if bad:
        raise HTTPException(422, f"unknown strategies {bad}")
    params = clean_params(r.model, r.params)
    if "n_estimators" in params:
        params["n_estimators"] = min(params["n_estimators"], r.n_estimators_cap)       # keep CV affordable on a free CPU

    def work(job: Job):
        feats = T.feature_list(r.feature_groups)
        df = D.labelled()
        df = df[df.year <= r.train_end]
        job.emit("status", {"msg": f"{len(df)} labelled rows, {len(feats)} features"})
        res = CV.compare_strategies(df, feats, r.model, params, r.task, r.strategies, progress=lambda m: job.emit("status", {"msg": m}))
        res["model"] = REGISTRY[r.model]["label"]
        res["n_rows"] = int(len(df))
        return res
    job = manager.submit("cv", f"CV: {REGISTRY[r.model]['label']}", work)
    return job.public()


# ---------------------------------------------------------------------------------------- train
class TrainReq(BaseModel):
    task: Literal["clf", "reg"] = "clf"
    model: str = "rf_clf"
    params: dict = {}
    feature_groups: list[str] = []
    tuner: Literal["none", "grid", "random", "optuna"] = "none"
    budget: int = Field(12, ge=3, le=40)
    balance: Literal["none", "class_weight", "smote"] = "none"
    train_end: int = Field(2015, ge=2005, le=2021)
    seed: int = 42
    name: str | None = Field(None, max_length=40)


def summarize(run: dict) -> dict:
    """Light JSON description of a run (no model / frames)."""
    keep = ("id", "label", "family", "config", "best_params", "metrics_train", "metrics_test", "metrics_default_params_test", "n_train", "n_test", "test_years",
            "seconds", "fit_seconds", "timed_out", "name", "trials")
    s = {k: run[k] for k in keep if k in run}
    s["task"] = run["config"]["task"]
    s["model_key"] = run["config"]["model"]
    return s


@router.post("/train")
def train(r: TrainReq):
    if r.model not in REGISTRY or REGISTRY[r.model]["task"] != r.task:
        raise HTTPException(422, "model does not match task")
    check_features(r.feature_groups)
    params = clean_params(r.model, r.params)
    cfg = T.TrainConfig(task=r.task, model=r.model, params=params, feature_groups=r.feature_groups, tuner=r.tuner, budget=r.budget,
                        balance=r.balance, train_end=r.train_end, seed=r.seed)
    cfg_hash = manager.hash({k: v for k, v in cfg.__dict__.items()})

    def work(job: Job):
        res = T.run_training(cfg, lambda kind, data: job.emit(kind, data))
        res["name"] = r.name
        res["summary"] = None
        rid = manager.add_run(res, cfg_hash)
        res["summary"] = summarize(res)
        job.run_id = rid
        return res["summary"]
    job = manager.submit("train", f"{REGISTRY[r.model]['label']} ({r.tuner})", work, cfg_hash)
    return job.public()


def champion_run() -> dict:
    """The deployed champion as a pseudo-run so Evaluate/Explain/Compare work on it directly."""
    run = manager.get_run("champion")
    if run is None:
        from ml import advisory
        pr = pd.read_parquet(C.DATA_DIR / "predictions_holdout.parquet").rename(columns={"failure": "y"})
        P = D.panel()[["dist_code", "year", "district"]]
        frame = pr.merge(P, on=["dist_code", "year"], how="left")
        meta = D.champion_meta()
        run = {"id": "champion", "label": "Champion: Random Forest (deployed)", "family": "Ensemble (bagging)", "name": "Champion",
               "config": {"task": "clf", "model": "rf_clf", "tuner": "offline (2000-2004 validation)", "balance": "none", "train_end": 2022, "features": len(meta["features"])},
               "best_params": {"n_estimators": 500, "min_samples_leaf": 10, "max_features": 0.2}, "trials": [],
               "metrics_test": meta["metrics"]["holdout_2016_2022"], "metrics_train": meta["metrics"]["dev_2005_2015"], "metrics_default_params_test": None,
               "n_train": int(len(D.labelled())), "n_test": int((frame.year >= 2016).sum()), "test_years": [2016, 2022], "seconds": 0, "fit_seconds": 0,
               "timed_out": False, "_model": advisory.champion()["clf"], "_frame": frame, "_features": meta["features"], "_train": D.labelled(), "pinned": True}
        run["summary"] = summarize(run)
        manager.runs["champion"] = run
        manager.runs.move_to_end("champion", last=False)
    return run


def get_run(rid: str) -> dict:
    if rid == "champion":
        return champion_run()
    run = manager.get_run(rid)
    if not run:
        raise HTTPException(404, f"Run '{rid}' not found. Runs last 24 h. Train it again.")
    return run


@router.get("/runs")
def runs(task: str | None = None):
    champion_run()
    out = [r["summary"] for r in list(manager.runs.values()) if r.get("summary") and not r["id"].startswith("_")]
    return {"runs": [r for r in out if task is None or r["task"] == task]}


@router.get("/runs/{rid}")
def run_detail(rid: str):
    return get_run(rid)["summary"]


# ---------------------------------------------------------------------------------------- preset models
PRESETS = {"clf": ["logreg", "nb", "knn_clf", "dt_clf", "rf_clf", "et_clf", "gb_clf", "xgb_clf", "lgb_clf", "mlp_clf"],
           "reg": ["linreg", "ridge", "lasso", "knn_reg", "dt_reg", "rf_reg", "gb_reg", "xgb_reg", "lgb_reg", "mlp_reg"]}


def seed_presets() -> None:
    """Train the standard algorithms once in the background (default settings, years <= 2015), so Compare and Graphs
    show every algorithm without any clicks. Same settings as the 'Train all' button, so those clicks come from cache."""
    import traceback
    for task, keys in PRESETS.items():
        for key in keys:
            try:
                cfg = T.TrainConfig(task=task, model=key, params=clean_params(key, {}), feature_groups=[], tuner="none", budget=12, balance="none", train_end=2015, seed=42)
                h = manager.hash(dict(cfg.__dict__))
                if h in manager.cache:
                    continue
                res = T.run_training(cfg)
                res.update({"name": "Preset", "pinned": True, "id": "pending"})
                res["summary"] = summarize(res)
                rid = manager.add_run(res, h)
                res["summary"]["id"] = rid
            except Exception:
                traceback.print_exc()


# ---------------------------------------------------------------------------------------- algorithm graphs
def graph_run(rid: str) -> dict:
    """The champion's graphs are drawn from the same settings trained on years <= 2015 and tested on the unseen 2016-2022."""
    if rid != "champion":
        return get_run(rid)
    run = manager.runs.get("_champion_graph")
    if run is None:
        cfg = T.TrainConfig(task="clf", model="rf_clf", params={"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.2}, train_end=2015)
        run = T.run_training(cfg)
        run.update({"id": "_champion_graph", "created": 0, "pinned": True, "name": "Champion settings", "summary": {}})
        manager.runs["_champion_graph"] = run
    return run


@router.post("/graphs/{rid}")
def graphs(rid: str, learning: bool = False):
    from ml import graphs as G
    run = graph_run(rid)
    if "_graphs" not in run:
        run["_graphs"] = G.algorithm_graphs(run, learning=False)
    if learning and not run.get("_learning"):
        lc = G._learning_curve(run) if run["config"]["model"] not in ("svm_clf", "stack_clf", "voting_clf") else None
        run["_learning"] = [lc] if lc else [{"id": "learning", "kind": "note", "title": "Learning curve", "note": "Not computed for this model (too slow to refit several times)."}]
    return {"run": {"id": rid, "label": get_run(rid)["label"] if rid != "champion" else "Champion (Random Forest)", "family": run["family"], "task": run["config"]["task"],
                    "test_years": run["test_years"], "metrics_test": run["metrics_test"]},
            "graphs": run["_graphs"] + (run.get("_learning") or [])}


class OverlayReq(BaseModel):
    task: Literal["clf", "reg"] = "clf"
    runs: list[str] = []


@router.post("/curves/overlay")
def curves_overlay(r: OverlayReq):
    from ml import graphs as G
    ids = r.runs or [x["id"] for x in runs(r.task)["runs"] if x["id"] != "champion"]
    rs = [get_run(i) for i in ids[:14]]
    rs = [x for x in rs if x["config"]["task"] == r.task]
    return G.overlay(rs) if r.task == "clf" else G.overlay_reg(rs)


# ---------------------------------------------------------------------------------------- evaluate
class EvalReq(BaseModel):
    threshold: float = Field(C.AMBER, ge=0.01, le=0.99)
    year_min: int | None = None
    year_max: int | None = None


def frame_of(run: dict, lo: int | None, hi: int | None) -> pd.DataFrame:
    f = run["_frame"]
    if run["id"] == "champion":                       # champion default = unseen 2016-2022 holdout; dev years on request
        lo, hi = lo or 2016, hi or 2022
    if lo is not None:
        f = f[f.year >= lo]
    if hi is not None:
        f = f[f.year <= hi]
    if f.empty:
        raise HTTPException(422, "no rows in that year range")
    return f


@router.post("/evaluate/{rid}")
def evaluate(rid: str, r: EvalReq):
    run = get_run(rid)
    f = frame_of(run, r.year_min, r.year_max)
    cfg = run["config"]
    out = {"run": run["summary"], "years": [int(f.year.min()), int(f.year.max())], "n": int(len(f))}
    if cfg["task"] == "clf":
        sc = E.clf_scores(f.y, f.p)
        out |= {"scores": sc, "confusion": E.confusion(f.y, f.p, r.threshold), "curves": E.curves(f.y, f.p),
                "ci": {"ROC-AUC": E.bootstrap(f.y, f.p, roc_auc_score), "PR-AUC": E.bootstrap(f.y, f.p, average_precision_score)},
                "by_year": E.breakdown(f, "year", r.threshold), "by_state": sorted(E.breakdown(f, "state", r.threshold), key=lambda x: -x["n"])[:15],
                "accuracy_note": f"Accuracy at {r.threshold:.2f} is {E.confusion(f.y, f.p, r.threshold)['accuracy'] * 100:.1f}%. Always saying “no failure” scores {(1 - sc['base_rate']) * 100:.1f}%. So judge by PR-AUC and recall, not accuracy."}
    else:
        out |= {"scores": E.reg_scores(f.y, f.p), "residuals": E.residuals(f.y, f.p)}
        yr = f.assign(e=(f.y - f.p) ** 2).groupby("year").e.mean() ** 0.5
        out["by_year"] = [{"year": int(y), "rmse": float(v)} for y, v in yr.items()]
        out["baseline_rmse"] = float(np.sqrt(((f.y - D.labelled().anomaly_pct.mean()) ** 2).mean()))
    return out


class CompareReq(BaseModel):
    a: str
    b: str
    threshold: float = Field(C.AMBER, ge=0.01, le=0.99)


@router.post("/compare")
def compare(r: CompareReq):
    a, b = get_run(r.a), get_run(r.b)
    if a["config"]["task"] != "clf" or b["config"]["task"] != "clf":
        raise HTTPException(422, "comparison supports classification runs")
    fa, fb = frame_of(a, 2016, 2022), frame_of(b, 2016, 2022)
    m = fa[["dist_code", "year", "y", "p"]].merge(fb[["dist_code", "year", "p"]], on=["dist_code", "year"], suffixes=("_a", "_b"))
    if len(m) < 100:
        raise HTTPException(422, "runs share too few test rows (train both with the same 'train until' year)")
    res = E.compare(m.y, m.p_a, m.p_b, r.threshold)
    res |= {"n": int(len(m)), "a": {"label": a["label"], "scores": E.clf_scores(m.y, m.p_a)}, "b": {"label": b["label"], "scores": E.clf_scores(m.y, m.p_b)}}
    return res


# ---------------------------------------------------------------------------------------- explain
@router.post("/explain/{rid}")
def explain(rid: str):
    run = get_run(rid)
    if "_importance" not in run:
        feats, tr = run["_features"], run["_train"]
        target = "failure" if run["config"]["task"] == "clf" else "anomaly_pct"
        run["_importance"] = X.global_importance(run["_model"], run["config"]["model"], tr[feats], tr[target], run["config"]["task"])
    return run["_importance"]


class LocalReq(BaseModel):
    dist_code: int
    year: int = Field(2022, ge=1991, le=2026)


@router.post("/explain/{rid}/district")
def explain_district(rid: str, r: LocalReq):
    run = get_run(rid)
    P = D.panel()
    row = P[(P.dist_code == r.dist_code) & (P.year == r.year)]
    if row.empty:
        raise HTTPException(404, "district-year not found")
    feats = run["_features"]
    X1 = row[feats].astype(float).reset_index(drop=True)
    res = X.local_explanation(run["_model"], run["config"]["model"], X1)
    model = run["_model"]
    res["prediction"] = float(model.predict_proba(X1)[0, 1]) if run["config"]["task"] == "clf" else float(model.predict(X1)[0])
    res["district"] = f"{row.district.iloc[0]}, {row.state.iloc[0]}"
    return res


# ---------------------------------------------------------------------------------------- decision controls
class ThrReq(BaseModel):
    run: str = "champion"
    mode: Literal["cost", "budget"] = "cost"
    cost_ratio: float = Field(5.0, ge=1, le=50)
    budget: int = Field(60, ge=5, le=400)
    year_min: int = 2005
    year_max: int = 2022


@router.post("/threshold/optimise")
def threshold_optimise(r: ThrReq):
    run = get_run(r.run)
    if run["config"]["task"] != "clf":
        raise HTTPException(422, "classification runs only")
    f = run["_frame"]
    f = f[(f.year >= r.year_min) & (f.year <= r.year_max)]
    if r.mode == "cost":
        best = E.best_threshold(f.y, f.p, r.cost_ratio)
        grid = [E.confusion(f.y, f.p, float(t)) | {"cost": 0} for t in np.linspace(0.05, 0.8, 16)]
        for g in grid:
            g["cost"] = g["fn"] * r.cost_ratio + g["fp"]
        return {"best": best, "curve": [{"threshold": g["threshold"], "cost": g["cost"], "recall": g["recall"], "precision": g["precision"]} for g in grid],
                "reading": f"If a miss costs {r.cost_ratio:g}× a false alarm, the cheapest alert is P ≥ {best['threshold']:.2f}. It catches {best['recall'] * 100:.0f}% of failures and flags {best['flagged_share'] * 100:.0f}% of districts."}
    rows = []
    for y, d in f.groupby("year"):
        n_alert = max(1, int(round(r.budget * len(d) / 480)))
        top = d.nlargest(n_alert, "p")
        rows.append({"year": int(y), "visited": n_alert, "failures": int(d.y.sum()), "caught": int(top.y.sum()), "recall": float(top.y.sum() / d.y.sum()) if d.y.sum() else None,
                     "precision": float(top.y.mean())})
    rec = np.nanmean([x["recall"] for x in rows if x["recall"] is not None])
    prec = np.mean([x["precision"] for x in rows])
    return {"by_year": rows, "mean_recall": float(rec), "mean_precision": float(prec),
            "reading": f"Visiting the top {r.budget} districts a year reaches {rec * 100:.0f}% of real failures. {prec * 100:.0f}% of visits hit a failure (random: about {f.y.mean() * 100:.0f}%)."}
