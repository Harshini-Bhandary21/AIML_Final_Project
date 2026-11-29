"""Live training + tuning (rubric F).

Protocol (leakage-safe, same idea as the original project):
  * train = labelled years <= train_end (default 2015); test = the unseen years after it up to 2022 (default = 2016-2022 holdout)
  * hyper-parameter tuning uses ONLY the training years, through forward-chaining inner validation (train on earlier
    years, validate on later ones), so the test years never influence any choice;
  * imbalance handling (class_weight / SMOTE) is applied inside each fit, never to validation or test rows.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer

from . import config as C
from . import data as D
from . import evaluate as E
from .cv import predict, score
from .models import REGISTRY, build_model, defaults

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TrainConfig:
    task: str = "clf"                       # clf | reg
    model: str = "rf_clf"
    params: dict = field(default_factory=dict)
    feature_groups: list[str] = field(default_factory=list)   # empty -> champion's 79 features
    tuner: str = "none"                     # none | grid | random | optuna
    budget: int = 12                        # trials for random / optuna
    balance: str = "none"                   # none | class_weight | smote (clf only)
    train_end: int = 2015
    seed: int = 42


def feature_list(groups: list[str]) -> list[str]:
    g = D.feature_groups()
    if not groups:
        return D.default_features()
    cols: list[str] = []
    for name in groups:
        cols += [c for c in g.get(name, []) if c not in cols]
    return cols


def fit_one(cfg: TrainConfig, params: dict, X: pd.DataFrame, y: pd.Series):
    """Fit one model, applying the chosen imbalance strategy to the training rows only."""
    cw = "balanced" if (cfg.balance == "class_weight" and cfg.task == "clf") else None
    m = build_model(cfg.model, params, cfg.seed, cw)
    Xf, yf = X, y
    if cfg.balance == "smote" and cfg.task == "clf" and y.sum() >= 6:
        Xi = SimpleImputer(strategy="median").fit_transform(X)
        Xf, yf = SMOTE(random_state=cfg.seed, k_neighbors=5).fit_resample(Xi, y)
        Xf = pd.DataFrame(Xf, columns=X.columns)
    m.fit(Xf, yf)
    return m


def inner_folds(df: pd.DataFrame, n: int = 3):
    """Forward-chaining folds inside the training years: validate on the last n year-blocks."""
    yrs = np.sort(df.year.unique())
    blocks = np.array_split(yrs[-9:], n)
    for b in blocks:
        tr = np.flatnonzero(df.year.values < b[0])
        va = np.flatnonzero(np.isin(df.year.values, b))
        if len(tr) > 200 and len(va) > 20:
            yield tr, va


def cv_score(cfg: TrainConfig, params: dict, df: pd.DataFrame, feats: list[str]) -> float:
    target = "failure" if cfg.task == "clf" else "anomaly_pct"
    vals = []
    for tr, va in inner_folds(df):
        m = fit_one(cfg, params, df.iloc[tr][feats], df.iloc[tr][target].astype(int) if cfg.task == "clf" else df.iloc[tr][target])
        s = score(cfg.task, df.iloc[va][target], predict(m, df.iloc[va][feats], cfg.task))
        v = s["PR-AUC"] if cfg.task == "clf" else -s["RMSE"]
        vals.append(v)
    return float(np.nanmean(vals))


def _sample(spec: dict, rng: np.random.Generator):
    if spec["type"] == "cat":
        return spec["choices"][rng.integers(len(spec["choices"]))]
    lo, hi = spec["min"], spec["max"]
    v = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if spec.get("log") else float(rng.uniform(lo, hi))
    return int(round(v)) if spec["type"] == "int" else v


def tune(cfg: TrainConfig, df: pd.DataFrame, feats: list[str], log: Callable[[str, dict], None], deadline: float):
    """Return (best_params, trials[]) for the chosen tuner; stops early at the deadline."""
    specs = [p for p in REGISTRY[cfg.model]["params"]]
    base = {**defaults(cfg.model), **cfg.params}
    trials: list[dict] = []
    if cfg.tuner == "none" or not specs:
        return base, trials
    # keep tuning affordable on a free CPU: cap ensemble size while searching, restore afterwards
    cheap = {"n_estimators": min(int(base.get("n_estimators", 100)), 150)} if "n_estimators" in base else {}
    best = (-np.inf, base)

    def run(p: dict):
        nonlocal best
        if time.time() > deadline:
            return None
        s = cv_score(cfg, {**p, **cheap}, df, feats)
        trials.append({"trial": len(trials) + 1, "score": s, "params": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in p.items()}})
        if s > best[0]:
            best = (s, p)
        log("trial", {"trial": len(trials), "score": s, "best": best[0], "params": trials[-1]["params"]})
        return s

    rng = np.random.default_rng(cfg.seed)
    tuned = [s for s in specs if s["name"] not in ("n_estimators", "max_depth") or cfg.model in ("dt_clf", "dt_reg", "gb_clf", "gb_reg", "xgb_clf", "xgb_reg")]
    tuned = tuned[:4]
    if cfg.tuner == "grid":
        grids = []
        for s in tuned[:3]:                           # at most 3 params x 3 values = 27 combos, then thinned to the budget
            if s["type"] == "cat":
                grids.append([(s["name"], c) for c in s["choices"]])
            else:
                lo, hi = s["min"], s["max"]
                vals = np.exp(np.linspace(np.log(lo), np.log(hi), 3)) if s.get("log") else np.linspace(lo, hi, 3)
                vals = [int(round(v)) if s["type"] == "int" else float(v) for v in vals]
                d = base[s["name"]]
                vals = sorted(set([min(vals, key=lambda v: abs(v - d))] + vals))
                grids.append([(s["name"], v) for v in vals])
        combos = [dict(c) for c in itertools.product(*grids)]
        rng.shuffle(combos)
        for c in combos[:max(cfg.budget, 6)]:
            if run({**base, **c}) is None:
                break
    elif cfg.tuner == "random":
        for _ in range(cfg.budget):
            if run({**base, **{s["name"]: _sample(s, rng) for s in tuned}}) is None:
                break
    elif cfg.tuner == "optuna":
        def objective(trial):
            p = dict(base)
            for s in tuned:
                if s["type"] == "cat":
                    p[s["name"]] = trial.suggest_categorical(s["name"], s["choices"])
                elif s["type"] == "int":
                    p[s["name"]] = trial.suggest_int(s["name"], s["min"], s["max"], log=bool(s.get("log")))
                else:
                    p[s["name"]] = trial.suggest_float(s["name"], s["min"], s["max"], log=bool(s.get("log")))
            s_ = run(p)
            if s_ is None:
                trial.study.stop()
                return -1e9
            return s_
        optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.seed)).optimize(objective, n_trials=cfg.budget)
    return best[1], trials


def run_training(cfg: TrainConfig, log: Callable[[str, dict], None] | None = None) -> dict:
    """Train (and tune) one configuration; returns a JSON-ready result plus the fitted model and test frame."""
    log = log or (lambda *_: None)
    t0 = time.time()
    deadline = t0 + C.MAX_JOB_SECONDS
    P = D.labelled()
    target = "failure" if cfg.task == "clf" else "anomaly_pct"
    feats = feature_list(cfg.feature_groups)
    tr = P[P.year <= cfg.train_end].reset_index(drop=True)
    te = P[(P.year > cfg.train_end) & (P.year <= C.LAST_LABEL_YEAR)].reset_index(drop=True)
    if te.empty:
        raise ValueError("train_end leaves no test years; use a value <= 2021")
    log("status", {"msg": f"{len(tr)} training rows ({int(tr.year.min())}-{cfg.train_end}), {len(te)} unseen test rows, {len(feats)} features"})
    params, trials = tune(cfg, tr, feats, log, deadline)
    log("status", {"msg": "fitting final model on all training years"})
    t1 = time.time()
    # undo the tuning-time cap on ensemble size: final model uses the user's n_estimators
    if "n_estimators" in params and cfg.params.get("n_estimators"):
        params["n_estimators"] = cfg.params["n_estimators"]
    model = fit_one(cfg, params, tr[feats], tr[target].astype(int) if cfg.task == "clf" else tr[target])
    fit_s = time.time() - t1
    ptr, pte = predict(model, tr[feats], cfg.task), predict(model, te[feats], cfg.task)
    if cfg.task == "clf":
        m_tr, m_te = E.clf_scores(tr[target], ptr), E.clf_scores(te[target], pte)
    else:
        m_tr, m_te = E.reg_scores(tr[target], ptr), E.reg_scores(te[target], pte)
    frame = te[["dist_code", "year", "state", "district", "irrig_lag"]].copy()
    frame["y"] = te[target].values
    frame["p"] = pte
    # "before tuning" comparison with the default parameters of the same model
    base_te = None
    if trials:
        mb = fit_one(cfg, {**defaults(cfg.model), **cfg.params}, tr[feats], tr[target].astype(int) if cfg.task == "clf" else tr[target])
        pb = predict(mb, te[feats], cfg.task)
        base_te = E.clf_scores(te[target], pb) if cfg.task == "clf" else E.reg_scores(te[target], pb)
    return {"config": cfg.__dict__ | {"features": len(feats)}, "label": REGISTRY[cfg.model]["label"], "family": REGISTRY[cfg.model]["family"],
            "best_params": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in params.items()}, "trials": trials,
            "metrics_train": m_tr, "metrics_test": m_te, "metrics_default_params_test": base_te,
            "n_train": int(len(tr)), "n_test": int(len(te)), "test_years": [int(te.year.min()), int(te.year.max())],
            "seconds": round(time.time() - t0, 1), "fit_seconds": round(fit_s, 2), "timed_out": time.time() > deadline,
            "_model": model, "_frame": frame, "_features": feats, "_train": tr, "_test": te}
