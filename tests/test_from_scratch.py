"""Fast sanity checks: each from-scratch model matches its scikit-learn twin (or learns clearly) on small synthetic data."""
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn import linear_model as sk_lin, tree as sk_tree, neighbors as sk_nn, naive_bayes as sk_nb
import from_scratch as S

Xc, yc = make_classification(1200, 12, n_informative=5, weights=[0.85], random_state=1)
Xr, yr = make_regression(1200, 12, n_informative=5, noise=15, random_state=1)
tr, te = slice(0, 900), slice(900, None)


def close(a, b, tol=1e-3):
    assert np.allclose(a, b, atol=tol), (a[:3], b[:3])


def test_linear_family_matches_sklearn():
    for mine, lib in [(S.LinearRegression(), sk_lin.LinearRegression()), (S.Ridge(5.0), sk_lin.Ridge(5.0)),
                      (S.Lasso(0.2), sk_lin.Lasso(0.2, max_iter=5000)), (S.ElasticNet(0.2, 0.5), sk_lin.ElasticNet(0.2, l1_ratio=0.5, max_iter=5000))]:
        close(mine.fit(Xr[tr], yr[tr]).predict(Xr[te]), lib.fit(Xr[tr], yr[tr]).predict(Xr[te]), 1e-2)


def test_logistic_matches_sklearn():
    lib = sk_lin.LogisticRegression(C=1.0, max_iter=2000).fit(Xc[tr], yc[tr])
    close(S.LogisticRegression(1.0).fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1], lib.predict_proba(Xc[te])[:, 1], 1e-3)


def test_naive_bayes_and_knn_match_sklearn():
    close(S.GaussianNB().fit(Xc[tr], yc[tr]).predict_proba(Xc[te]), sk_nb.GaussianNB().fit(Xc[tr], yc[tr]).predict_proba(Xc[te]), 1e-6)
    close(S.KNNClassifier(15, "distance").fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1],
          sk_nn.KNeighborsClassifier(15, weights="distance").fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1], 1e-6)
    close(S.KNNRegressor(10).fit(Xr[tr], yr[tr]).predict(Xr[te]), sk_nn.KNeighborsRegressor(10).fit(Xr[tr], yr[tr]).predict(Xr[te]), 1e-6)


def test_decision_tree_matches_sklearn():
    for crit in ("gini", "entropy"):
        a = S.DecisionTree("clf", crit, 5, 10).fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1]
        b = sk_tree.DecisionTreeClassifier(criterion=crit, max_depth=5, min_samples_leaf=10, random_state=0).fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1]
        assert np.mean(np.abs(a - b) < 1e-6) >= 0.95       # equal-gain ties are broken differently by sklearn's random feature order
    close(S.DecisionTree("reg", None, 6, 10).fit(Xr[tr], yr[tr]).predict(Xr[te]),
          sk_tree.DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=0).fit(Xr[tr], yr[tr]).predict(Xr[te]), 1e-6)


def test_ensembles_and_boosters_learn():
    for m in [S.RandomForest("clf", 40, None, 5, 0.4), S.ExtraTrees("clf", 40, None, 5, 0.4), S.GradientBoosting("clf", 40),
              S.SVC(),
              S.StackingClassifier(lambda: [S.LogisticRegression(), S.GradientBoosting("clf", 30)])]:
        assert S.roc_auc(yc[te], m.fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1]) > (0.78 if isinstance(m, S.SVC) else 0.85), type(m).__name__
    for m in [S.RandomForest("reg", 40, None, 5, 0.5), S.ExtraTrees("reg", 40, None, 5, 0.5), S.GradientBoosting("reg", 60),
              S.SVR(gamma=0.02), S.PolynomialRegression()]:
        assert S.reg_scores(yr[te], m.fit(Xr[tr], yr[tr]).predict(Xr[te]))["R2"] > 0.7, type(m).__name__


def test_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    s = np.random.default_rng(0).random(len(yc))
    assert abs(S.roc_auc(yc, s) - roc_auc_score(yc, s)) < 1e-12 and abs(S.average_precision(yc, s) - average_precision_score(yc, s)) < 1e-12
