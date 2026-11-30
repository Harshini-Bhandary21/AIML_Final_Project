# From-scratch implementations

Every algorithm in the rice early-warning app, written with **NumPy only** (no scikit-learn inside the
models). Use it in the viva to show that you understand what each model does, not just how to call it.

```
cd app
.venv/bin/python -m pytest tests/test_from_scratch.py      # 6 quick checks against the libraries on small synthetic data
.venv/bin/python -m from_scratch.compare                   # scratch vs library on the REAL rice data (same split as the app)
.venv/bin/python -m from_scratch.compare --only ridge rf_clf
```

| File | Models | Core idea (one line) |
|---|---|---|
| `linear.py` | Linear, Ridge, Lasso, Elastic Net, Logistic, Polynomial | OLS by least squares; Ridge closed form `(XᵀX+αI)⁻¹Xᵀy`; Lasso/EN by coordinate descent (soft-threshold); Logistic by Newton–Raphson (L2) or FISTA (L1); Polynomial = squares/products of the top-k features + Ridge |
| `naive_bayes_knn.py` | Gaussian Naive Bayes, k-NN (clf + reg) | Bayes rule with independent Gaussians; Euclidean distance to the k closest training rows |
| `tree.py` | Decision Tree (clf + reg) | Greedy CART: at each node scan every threshold of every feature (sorting + cumulative sums), keep the split with the best Gini / entropy / MSE gain |
| `forest.py` | Random Forest, Extra Trees | Many trees on bootstrap rows + random feature subsets; average. Extra Trees: random thresholds, no bootstrap |
| `boosting.py` | Gradient Boosting | Add small trees one at a time, each fitted to the gradient of the loss; for classification each leaf gets a Newton step `Σ(y−p) / Σ p(1−p)` (Friedman's TreeBoost) |
| `svm.py` | SVM (SVC), SVR | RBF kernel approximated by Random Fourier Features + primal hinge / ε-insensitive loss (Pegasos for SVC, Adam for SVR) |
| `ensembles.py` | Stacking | Meta logistic regression learns how to combine base models using their out-of-fold predictions |
| `utils.py` | Imputer, Scaler, Pipeline, metrics | Median impute, z-score, ROC-AUC (rank formula), PR-AUC (average precision), log-loss, RMSE, MAE, R² |

## Honest differences from the libraries
* **SVM is an approximation.** An exact kernel SVM needs a 7,826 × 7,826 kernel matrix and an SMO solver; we use Random
  Fourier Features instead, so scores differ slightly from `sklearn.svm.SVC/SVR`.
* **Trees:** when two splits have exactly equal gain, scikit-learn breaks the tie by random feature order, we take the first.
  On synthetic data this changes the Gini tree on a few percent of rows; entropy and regression trees came out identical.
* **Random forest / extra trees / boosting** use different random numbers than the libraries, so results match closely but not digit for digit.
* **Simplifications:** no class weights or SMOTE, no categorical features, no GPU / multi-threading, no early stopping.
* Hyper-parameter tuning (grid / random / Optuna) still lives in the app; the scratch models take the same parameters.

## Results on the real rice data (train ≤ 2015, unseen test 2016–2021, app default parameters)
Classification, PR-AUC (higher is better) / Regression, RMSE in anomaly % points (lower is better).

| Model | Library | From scratch |
|---|---|---|
| Logistic Regression | 0.1991 | 0.1990 |
| Gaussian Naive Bayes | 0.1278 | 0.1273 |
| k-NN (clf) | 0.1835 | 0.1835 |
| SVM (RBF) | 0.1876 | 0.1953 (kernel approximated) |
| Decision Tree | 0.1693 | 0.1693 |
| Random Forest | 0.2123 | 0.2065 |
| Extra Trees | 0.2021 | 0.2031 |
| Gradient Boosting | 0.2114 | 0.2169 |
| Stacking (LogReg + RF + Gradient Boosting) | 0.2156 | 0.2070 |
| Linear Regression | 23.535 | 23.535 |
| Ridge | 23.518 | 23.518 |
| Lasso | 23.509 | 23.509 |
| Elastic Net | 23.389 | 23.389 |
| Polynomial (top-k) | 23.191 | 23.089 |
| k-NN (reg) | 22.541 | 22.541 |
| SVR (RBF) | 22.828 | 23.142 (kernel approximated) |
| Decision Tree (reg) | 22.626 | 22.626 |
| Random Forest (reg) | 21.970 | 21.919 |
| Extra Trees (reg) | 21.993 | 21.973 |
| Gradient Boosting (reg) | 22.426 | 22.563 |

Deterministic models (linear, k-NN, Naive Bayes, single trees) match to 3–4 decimals. Random / boosted models land within
about ±0.009 PR-AUC or ±0.15 RMSE of the library (different random numbers, tie-breaking, and a simplified Huber loss),
which is far smaller than the gap between a model and the "always guess the base rate / mean" baseline. Speed: the scratch
versions are 4–70× slower, because the libraries are compiled C++.
