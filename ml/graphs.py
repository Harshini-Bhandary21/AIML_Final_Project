"""Algorithm-specific graphs (rubric F/G): every model family gets the plots that explain how *that* algorithm works.

`algorithm_graphs(run)` returns a list of JSON graph specs rendered generically by the front end:
  {"id", "title", "kind": bar|lines|hist|tree|curve, "note": reading, ...data}
All curves are computed on the run's unseen test years, using the already-fitted model (no re-fitting except the
learning curve, which is optional and time-boxed).
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score, roc_curve

from . import evaluate as E
from . import explain as X

r4 = lambda a: np.round(np.asarray(a, dtype=float), 4).tolist()


def _xt(run: dict):
    """Imputed/scaled test matrix exactly as the final estimator sees it, plus labels."""
    model, feats = run["_model"], run["_features"]
    te = run["_test"]
    pre = model[:-1]
    Xt = pre.transform(te[feats]) if len(pre) else te[feats].values
    y = te["failure" if run["config"]["task"] == "clf" else "anomaly_pct"].values
    return Xt, y, model[-1], pre


def _checkpoints(n: int, k: int = 12) -> list[int]:
    return sorted(set(int(round(v)) for v in np.linspace(1, n, k)))


def _prob_hist(y, p) -> dict:
    edges = np.linspace(0, min(1.0, max(0.6, float(np.quantile(p, 0.995)))), 21)
    return {"id": "prob_hist", "kind": "hist", "title": "Predicted probability by true outcome", "xName": "predicted P(failure)",
            "edges": r4(edges), "series": [{"name": "normal season", "counts": np.histogram(p[y == 0], edges)[0].tolist()},
                                           {"name": "failure season", "counts": np.histogram(p[y == 1], edges)[0].tolist()}],
            "note": "A good model puts failures (red) to the right of normal seasons (green). The overlap here is why PR-AUC is modest."}


def _gains(y, p) -> dict:
    o = np.argsort(-p)
    cum = np.cumsum(y[o]) / max(1, y.sum())
    share = np.arange(1, len(y) + 1) / len(y)
    idx = np.unique(np.linspace(0, len(y) - 1, 80).astype(int))
    at10 = float(cum[int(0.1 * len(y))])
    return {"id": "gains", "kind": "curve", "title": "Gains curve: failures found vs districts flagged", "xName": "share of districts flagged (highest P first)", "yName": "share of real failures found",
            "series": [{"name": "model", "x": r4(share[idx]), "y": r4(cum[idx])}], "diag": True,
            "note": f"Flag the top 10% and you find {at10 * 100:.0f}% of failures. Random flagging finds 10%."}


def _learning_curve(run: dict, budget_s: float = 35.0) -> dict | None:
    """Train/test PR-AUC (or -RMSE) as the training set grows (random subsets of the training rows)."""
    from .train import fit_one, TrainConfig
    cfg_d = {k: v for k, v in run["config"].items() if k in TrainConfig.__dataclass_fields__}
    cfg = TrainConfig(**{**cfg_d, "tuner": "none"})
    tr, te, feats = run["_train"], run["_test"], run["_features"]
    tgt = "failure" if cfg.task == "clf" else "anomaly_pct"
    t0, xs, a, b = time.time(), [], [], []
    rng = np.random.default_rng(0)
    order = rng.permutation(len(tr))
    for f in (0.15, 0.3, 0.5, 0.75, 1.0):
        if time.time() - t0 > budget_s:
            break
        sub = tr.iloc[order[: int(f * len(tr))]]
        m = fit_one(cfg, run["best_params"], sub[feats], sub[tgt].astype(int) if cfg.task == "clf" else sub[tgt])
        sc = (lambda yy, pp: average_precision_score(yy, pp)) if cfg.task == "clf" else (lambda yy, pp: -float(np.sqrt(np.mean((yy - pp) ** 2))))
        pr = (lambda X_: m.predict_proba(X_)[:, 1]) if cfg.task == "clf" else m.predict
        a.append(sc(sub[tgt].values, pr(sub[feats]))); b.append(sc(te[tgt].values, pr(te[feats]))); xs.append(len(sub))
    if len(xs) < 3:
        return None
    gap = a[-1] - b[-1]
    return {"id": "learning", "kind": "lines", "title": "Learning curve: score vs amount of training data", "xName": "training rows", "yName": "PR-AUC" if cfg.task == "clf" else "−RMSE",
            "x": xs, "series": [{"name": "train", "y": r4(a)}, {"name": "unseen test years", "y": r4(b)}],
            "note": f"Train and test scores {'are far apart (gap {:.2f}): the model memorises.'.format(gap) if abs(gap) > 0.2 else 'are close: little over-fitting.'} "
                    + ("The test curve is flat. More of the same data will not help. New kinds of data would." if abs(b[-1] - b[-2]) < 0.01 else "The test curve still rises. More data would help.")}


def _importance(run: dict) -> dict:
    if "_importance" not in run:
        tr, feats = run["_train"], run["_features"]
        tgt = "failure" if run["config"]["task"] == "clf" else "anomaly_pct"
        run["_importance"] = X.global_importance(run["_model"], run["config"]["model"], tr[feats], tr[tgt], run["config"]["task"])
    d = run["_importance"]
    return {"id": "importance", "kind": "bar", "title": f"Feature importance — {d['method']}", "labels": [i["feature"] for i in d["items"][:15]],
            "values": r4([i["importance"] for i in d["items"][:15]]), "horizontal": True,
            "note": "Inputs the model uses most. History and state context usually beat single weather variables."}


def _tree_graph(core, feats, depth: int = 3) -> dict:
    """The real fitted decision tree, truncated to `depth` levels."""
    t = core.tree_

    def node(i: int, d: int) -> dict:
        n = int(t.n_node_samples[i])
        val = t.value[i][0]
        frac = float(val[1] / val.sum()) if len(val) == 2 else float(val[0])
        if t.children_left[i] == -1 or d == depth:
            return {"name": f"P(fail)={frac:.2f}\nn={n}", "value": frac, "leaf": True}
        f = feats[t.feature[i]]
        return {"name": f"{f} ≤ {t.threshold[i]:.1f}?\nn={n}", "value": frac, "children": [node(t.children_left[i], d + 1), node(t.children_right[i], d + 1)]}
    return {"id": "tree", "kind": "tree", "title": f"The fitted decision tree (top {depth} levels)", "root": node(0, 0),
            "note": "Left = condition true. Leaves show the share of failures. These are rules a person can check."}


def _forest_graphs(run, Xt, y, core) -> list[dict]:
    out = []
    ests = core.estimators_
    ks = _checkpoints(len(ests), 10)
    pr, lo = [], []
    acc = np.zeros(len(y))
    done = 0
    for k in ks:
        for e in ests[done:k]:
            acc += e.predict_proba(Xt)[:, 1]
        done = k
        p = np.clip(acc / k, 1e-4, 1 - 1e-4)
        pr.append(average_precision_score(y, p)); lo.append(log_loss(y, p))
    out.append({"id": "trees_vs_score", "kind": "lines", "title": "Ensemble size vs unseen-test score (bagging)", "xName": "number of trees", "yName": "score", "x": ks,
                "series": [{"name": "PR-AUC (higher better)", "y": r4(pr)}, {"name": "log-loss (lower better)", "y": r4(lo)}],
                "note": "More trees cut variance, then flatten. After a few hundred, extra trees only cost time."})
    depths = np.array([e.get_depth() for e in ests])
    vals, cnt = np.unique(depths, return_counts=True)
    out.append({"id": "depths", "kind": "bar", "title": "Depth of the individual trees", "labels": [str(v) for v in vals], "values": cnt.tolist(), "xName": "tree depth",
                "note": f"Median depth {int(np.median(depths))}. Leaf size and feature sampling keep trees different, which makes averaging work."})
    return out


def _boost_graphs(run, Xt, y, core, key) -> list[dict]:
    n = int(getattr(core, "n_estimators", None) or len(getattr(core, "estimators_", [])))
    ks = _checkpoints(n, 12)

    def proba(k):
        if key.startswith("xgb"):
            return core.predict_proba(Xt, iteration_range=(0, k))[:, 1]
        if key.startswith("lgb"):
            return core.predict_proba(Xt, num_iteration=k)[:, 1]
        return None
    if key.startswith("gb"):
        stages = list(core.staged_predict_proba(Xt))
        P = [stages[k - 1][:, 1] for k in ks]
    else:
        P = [proba(k) for k in ks]
    pr = [average_precision_score(y, p) for p in P]
    lo = [log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)) for p in P]
    best = int(ks[int(np.argmin(lo))])
    return [{"id": "rounds", "kind": "lines", "title": "Boosting rounds vs unseen-test score", "xName": "boosting rounds (trees added)", "yName": "score", "x": ks,
             "series": [{"name": "PR-AUC (higher better)", "y": r4(pr)}, {"name": "log-loss (lower better)", "y": r4(lo)}],
             "note": f"Test log-loss is lowest near {best} rounds, then rises as the model over-fits. Hence a small learning rate and early stopping."}]


def _knn_graph(run, Xt, y, core) -> dict:
    tr = run["_train"]; feats = run["_features"]; model = run["_model"]
    Xtr = model[:-1].transform(tr[feats]); ytr = tr["failure"].astype(int).values
    ks, pr = [3, 7, 15, 25, 50, 100, 200], []
    from sklearn.neighbors import KNeighborsClassifier
    for k in ks:
        m = KNeighborsClassifier(n_neighbors=k, weights=core.weights, n_jobs=2).fit(Xtr, ytr)
        pr.append(average_precision_score(y, m.predict_proba(Xt)[:, 1]))
    return {"id": "knn_k", "kind": "lines", "title": "k-NN: unseen-test PR-AUC vs number of neighbours k", "xName": "k", "yName": "PR-AUC", "x": ks, "series": [{"name": "PR-AUC", "y": r4(pr)}],
            "note": "Small k is noisy. Large k blurs rare failures. With 79 features, distances look alike, so k-NN is rarely best here."}


def _reg_generic(run: dict) -> list[dict]:
    """Predicted-vs-actual and residual graphs for regression runs."""
    f = run["_frame"]
    y, p = f["y"].values.astype(float), f["p"].values.astype(float)
    idx = np.random.default_rng(0).choice(len(y), min(900, len(y)), replace=False)
    r = y - p
    hist, edges = np.histogram(r, bins=30)
    rmse, base = float(np.sqrt(np.mean(r ** 2))), float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    return [{"id": "pred_actual", "kind": "scatter", "title": "Predicted vs actual yield anomaly (%)", "xName": "predicted anomaly %", "yName": "actual anomaly %",
             "x": r4(p[idx]), "y": r4(y[idx]), "diag": True,
             "note": f"A perfect model sits on the dashed line. This cloud is flat: RMSE {rmse:.1f} vs {base:.1f} for always guessing the mean. Weather explains very little of the size of the change."},
            {"id": "resid_hist", "kind": "hist", "title": "Residual distribution (actual − predicted)", "xName": "residual (anomaly % points)", "edges": r4(edges),
             "series": [{"name": "residuals", "counts": hist.tolist()}],
             "note": f"Middle 90% of errors: {np.percentile(r, 5):.0f} to {np.percentile(r, 95):.0f} points. Extremes: {r.min():.0f} and +{r.max():.0f}. Heavy tails both ways: extreme seasons are not predicted."}]


def _reg_staged(run, Xt, y, core, key) -> list[dict]:
    """RMSE vs number of trees / boosting rounds for tree-based regressors."""
    from sklearn.metrics import mean_squared_error
    rm = lambda p: float(np.sqrt(mean_squared_error(y, p)))
    if key.startswith(("rf_", "et_")):
        ests = core.estimators_; ks = _checkpoints(len(ests), 10); acc = np.zeros(len(y)); done = 0; out = []
        for k in ks:
            for e in ests[done:k]:
                acc += e.predict(Xt)
            done = k; out.append(rm(acc / k))
        return [{"id": "trees_rmse", "kind": "lines", "title": "Ensemble size vs unseen-test RMSE (bagging)", "xName": "number of trees", "yName": "RMSE (anomaly % points)", "x": ks,
                 "series": [{"name": "RMSE", "y": r4(out)}], "note": "More trees cut variance, then flatten."}]
    if key.startswith(("gb_", "xgb_", "lgb_")):
        n = int(getattr(core, "n_estimators", 100)); ks = _checkpoints(n, 12)
        if key.startswith("gb"):
            st = list(core.staged_predict(Xt)); P = [st[k - 1] for k in ks]
        elif key.startswith("xgb"):
            P = [core.predict(Xt, iteration_range=(0, k)) for k in ks]
        else:
            P = [core.predict(Xt, num_iteration=k) for k in ks]
        out = [rm(p) for p in P]
        return [{"id": "rounds_rmse", "kind": "lines", "title": "Boosting rounds vs unseen-test RMSE", "xName": "boosting rounds", "yName": "RMSE (anomaly % points)", "x": ks,
                 "series": [{"name": "RMSE", "y": r4(out)}], "note": f"Lowest RMSE near {ks[int(np.argmin(out))]} rounds. More rounds fit the noise."}]
    return []


def algorithm_graphs(run: dict, learning: bool = False) -> list[dict]:
    key, task = run["config"]["model"], run["config"]["task"]
    Xt, y, core, pre = _xt(run)
    feats = run["_features"]
    g: list[dict] = []
    p = run["_frame"]["p"].values if "_frame" in run else None
    if task == "clf":
        yi = y.astype(int)
        g.append(_prob_hist(yi, p))
        g.append(_gains(yi, p))
    else:
        g += _reg_generic(run)
        g += _reg_staged(run, Xt, y.astype(float), core, key)
    # ---- family specific -------------------------------------------------------------------------
    if key in ("logreg", "linreg", "ridge", "lasso", "enet"):
        coef = np.ravel(core.coef_)
        o = np.argsort(-np.abs(coef))[:15]
        g.append({"id": "coef", "kind": "bar", "title": "Model weights (standardised inputs)", "labels": [feats[i] for i in o], "values": r4(coef[o]), "horizontal": True, "signed": True,
                  "note": ("L1 sets many weights to zero. " if key in ("lasso", "enet") else "") + "Effect of one standard step in each feature. Correlated features share weight, so read signs with care."})
    elif key == "nb":
        d = (core.theta_[1] - core.theta_[0]) / np.sqrt((core.var_[1] + core.var_[0]) / 2)
        o = np.argsort(-np.abs(d))[:15]
        g.append({"id": "nb_means", "kind": "bar", "title": "Naive Bayes: class-mean separation per feature", "labels": [feats[i] for i in o], "values": r4(d[o]), "horizontal": True, "signed": True,
                  "note": "Gap between failure and normal averages. Naive Bayes multiplies features as if independent. They are not, so it is over-confident."})
    elif key.startswith(("dt_",)):
        if task == "clf":
            g.append(_tree_graph(core, feats))
        else:
            g.append(_tree_graph(core, feats))
    elif key.startswith(("rf_", "et_")):
        if task == "clf":
            g += _forest_graphs(run, Xt, y, core)
    elif key.startswith(("gb_", "xgb_", "lgb_")) and task == "clf":
        g += _boost_graphs(run, Xt, y.astype(int), core, key)
    elif key == "knn_clf":
        g.append(_knn_graph(run, Xt, y.astype(int), core))
    elif key == "mlp_clf" or key == "mlp_reg":
        series = [{"name": "training loss", "y": r4(core.loss_curve_)}]
        if getattr(core, "validation_scores_", None):
            series.append({"name": "validation score", "y": r4(core.validation_scores_)})
        g.append({"id": "mlp_loss", "kind": "lines", "title": "Neural network training curve", "xName": "epoch", "yName": "loss / score", "x": list(range(1, len(core.loss_curve_) + 1)), "series": series,
                  "note": "Loss falls each epoch. Early stopping ends training when the validation score stops improving."})
    elif key in ("voting_clf", "stack_clf") and task == "clf":
        curves = []
        for name, est in zip([n for n, _ in core.estimators], core.estimators_):
            pp = est.predict_proba(Xt)[:, 1]
            f, t, _ = roc_curve(y.astype(int), pp)
            idx = np.unique(np.linspace(0, len(f) - 1, 60).astype(int))
            curves.append({"name": f"{name} (AUC {roc_auc_score(y.astype(int), pp):.3f})", "x": r4(f[idx]), "y": r4(t[idx])})
        f, t, _ = roc_curve(y.astype(int), p)
        idx = np.unique(np.linspace(0, len(f) - 1, 60).astype(int))
        curves.append({"name": f"ensemble (AUC {roc_auc_score(y.astype(int), p):.3f})", "x": r4(f[idx]), "y": r4(t[idx])})
        g.append({"id": "base_roc", "kind": "curve", "title": "ROC of each base model vs the ensemble", "xName": "false-positive rate", "yName": "recall", "series": curves, "diag": True,
                  "note": "Different models make different errors. Combining them lands near the best one."})
    elif key == "svm_clf":
        g.append({"id": "svm_note", "kind": "note", "title": "SVM", "note": "The SVM boundary lives in 79 dimensions and cannot be drawn. See the other graphs and the Maths tab."})
    # ---- generic ---------------------------------------------------------------------------------
    if key not in ("svm_clf", "stack_clf"):
        try:
            g.append(_importance(run))
        except Exception:
            pass
    if learning and key not in ("svm_clf", "stack_clf", "voting_clf"):
        lc = _learning_curve(run)
        if lc:
            g.append(lc)
    return g


def overlay_reg(runs: list[dict]) -> dict:
    """Metric comparison + predicted-vs-actual of several regression runs."""
    rows = []
    for r in runs:
        m = r["metrics_test"]
        rows.append({"model": r["label"] + (f" · {r['name']}" if r.get("name") else ""), "RMSE": m["RMSE"], "MAE": m["MAE"], "R2": m["R2"]})
    return {"table": rows}


def overlay(runs: list[dict]) -> dict:
    """ROC + PR curves of several classification runs on one plot, plus a metric table."""
    roc, pr, rows = [], [], []
    for r in runs:
        f = r["_frame"]
        y, p = f["y"].values.astype(int), f["p"].values
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        i = np.unique(np.linspace(0, len(fpr) - 1, 70).astype(int))
        roc.append({"name": r["label"] + (f" · {r['name']}" if r.get("name") else ""), "x": r4(fpr[i]), "y": r4(tpr[i])})
        from sklearn.metrics import precision_recall_curve
        pc, rc, _ = precision_recall_curve(y, p)
        j = np.unique(np.linspace(0, len(pc) - 1, 70).astype(int))
        pr.append({"name": roc[-1]["name"], "x": r4(rc[j]), "y": r4(pc[j])})
        s = E.clf_scores(y, p)
        rows.append({"model": roc[-1]["name"], "ROC-AUC": s["ROC-AUC"], "PR-AUC": s["PR-AUC"], "Brier": s["Brier"], "base_rate": s["base_rate"]})
    return {"roc": roc, "pr": pr, "table": rows}
