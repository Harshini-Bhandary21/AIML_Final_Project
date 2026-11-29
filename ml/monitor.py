"""Production monitoring: data drift (PSI) and fairness gaps of the champion (rubric H)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import evaluate as E


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index of `actual` against `expected` (deciles of the training distribution)."""
    e, a = expected.dropna(), actual.dropna()
    if len(e) < 50 or len(a) < 20 or e.nunique() < 4:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift(year: int = 2026) -> dict:
    """PSI of every champion feature: `year` vs the training years. <0.1 stable, 0.1-0.25 shift, >0.25 major shift."""
    P = D.panel()
    train = P[(P.year <= C.LAST_LABEL_YEAR) & P.failure.notna()]
    cur = P[P.year == year]
    rows = [{"feature": f, "psi": psi(train[f], cur[f]), "description": D.describe_column(f)[0]} for f in D.default_features()]
    rows = [r for r in rows if np.isfinite(r["psi"])]
    rows.sort(key=lambda r: -r["psi"])
    flag = lambda v: "major" if v > 0.25 else "moderate" if v > 0.1 else "stable"
    for r in rows:
        r["status"] = flag(r["psi"])
    return {"year": year, "items": rows, "n_major": sum(r["status"] == "major" for r in rows), "n_moderate": sum(r["status"] == "moderate" for r in rows)}


def fairness(thr: float = C.AMBER) -> dict:
    """Recall / precision / false-alarm rate of the champion by state and by irrigation band (forward-chaining predictions)."""
    pr = pd.read_parquet(C.DATA_DIR / "predictions_holdout.parquet").rename(columns={"failure": "y"})
    pr["p"] = pr["p"].astype(float)
    pr["irrigation"] = pd.cut(pr.irrig_lag, [-0.01, 0.3, 0.6, 1.01], labels=["rainfed (<30%)", "partial (30-60%)", "irrigated (>60%)"]).astype(str)
    by_state = sorted(E.breakdown(pr, "state", thr), key=lambda r: -r["n"])
    by_irr = E.breakdown(pr, "irrigation", thr)
    rec = [r["recall"] for r in by_irr if r["failure_rate"] > 0]
    gap = (max(rec) - min(rec)) if rec else 0.0
    return {"threshold": thr, "by_state": by_state, "by_irrigation": by_irr, "recall_gap_irrigation": float(gap)}
