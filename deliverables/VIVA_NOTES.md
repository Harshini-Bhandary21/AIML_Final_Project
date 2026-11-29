# Viva notes — Rice Crop-Failure Early Warning

All numbers below were produced by the code in this repository (notebook / live app). If you re-run and they differ, quote yours.

## The 30-second story
Weather stress in four rice growth stages, plus a district's own history and irrigation, predicts crop failure **before** yields are published.
The label is the real PMFBY rule: yield < 80 % of the best-5-of-previous-7-years reference. Validation is leakage-safe (train on the past, test on later years),
and the weak spots are reported, not hidden.

## Key numbers
| | |
|---|---|
| Data | 480 districts, 20 states, 17,760 district-years (1990–2026); 10,774 have a yield label; 13.7 % of labelled seasons failed |
| Champion | Random Forest, 500 trees, min_samples_leaf 10, max_features 0.2, 79 features |
| Dev test 2005–2015 (forward-chaining) | ROC-AUC 0.812, PR-AUC 0.446 (base rate 0.139); at P ≥ 0.20: recall 78 %, precision 29 %, 37 % of districts flagged |
| **Unseen 2016–2022** | ROC-AUC 0.728 (95 % CI 0.70–0.76), PR-AUC 0.205 (base rate 0.097); at P ≥ 0.20: recall 47 %, precision 21 %, false-alarm rate 19 % |
| CV (RF, PR-AUC) | random hold-out 0.55, K-Fold 0.64, Stratified 0.64, Group-by-district 0.64, **Group-by-year 0.43, forward-chaining 0.44** |
| Model ladder on unseen years (PR-AUC) | LightGBM 0.219, RF 0.212, MLP 0.212, GB 0.211, XGB 0.211, ExtraTrees 0.202, LogReg 0.199, Decision Tree 0.169, Naive Bayes 0.128 |
| Tuning | Optuna on XGBoost: 0.211 → 0.210 on unseen years (no gain) |
| Regression of anomaly % | R² between −0.13 (linear) and +0.02 (RF) on unseen years: essentially unpredictable |
| Imputation test (RMSE, std units) | median 1.06, KNN 0.81, iterative (ML) 0.40 |
| PCA / clustering | 8 components hold 90 % of the variance of 27 stage features; K-means silhouette peaks at k = 3 (0.364) |

## Questions you will probably get

**1. Why is accuracy not your main metric?** Only ~14 % of seasons fail (9.7 % in the holdout), so "always normal" is 86–90 % accurate. I use PR-AUC, recall and the confusion matrix; the Evaluate page prints the "always normal" accuracy next to the model's.

**2. What is data leakage and where could it happen here?** Using information from the test period to build the model. Guards: reference yield uses only past years; SPEI and z-score normals use 1990–2004 only; zones use climate only, never yield; history/target-encoded features use strictly earlier years; tuning uses forward-chaining inside the training years; the 2016–2022 holdout was never used to choose anything. `tests/test_core.py` checks the splits.

**3. Why do random K-fold scores look better than forward-chaining?** Rows from the same year share weather and rows from the same district share history, so random folds put near-duplicates in train and test (0.64 vs 0.44 PR-AUC). Group-by-district is *not* worse than K-fold (0.640 vs 0.636), so it is time/weather overlap, not district identity, that leaks.

**4. Why is performance lower on 2016–2022 than 2005–2015?** ROC-AUC 0.73 vs 0.81, recall 47 % vs 78 %. I do not know the cause for certain. Plausible: a different era (irrigation expansion, new varieties, policy), a lower failure rate (9.7 % vs 13.9 %), and district yields from a different source (DES instead of ICRISAT). I report it as a limitation; I did not tune on it.

**5. Why Random Forest and not XGBoost?** RF was chosen on 2000–2004 validation years, before the holdout was touched. On the holdout the two are not significantly different on PR-AUC (paired-bootstrap CI of the difference −0.008 to +0.017 includes 0); at the fixed 0.20 threshold XGBoost makes more correct decisions (McNemar p = 0.03). Switching now would leak the test set into the choice.

**6. Why does Random Forest work here?** Bagging averages many decorrelated trees, so variance falls (Var = ρσ² + (1−ρ)σ²/B); trees need no scaling, tolerate correlated and skewed features, and capture interactions such as "dry spell × low irrigation".

**7. Bagging vs boosting?** Bagging trains trees independently on bootstrap samples and averages (reduces variance). Boosting trains trees sequentially, each fitting the residual/negative gradient of the current ensemble (reduces bias) and needs more careful tuning.

**8. What is SPEI?** Standardised Precipitation–Evapotranspiration Index: water balance D = P − PET fitted with a 3-parameter log-logistic on the district's 1990–2004 values, then mapped to a standard normal. SPEI ≤ −1 means drought for that district.

**9. What is SHAP and what did it show?** Shapley values from game theory: each feature's contribution to a single prediction (TreeSHAP is exact for trees). Top drivers of the champion are history and context features (std of past anomalies, state failure rate, irrigation-gap interaction), then weather.

**10. Why is weather only a weak single predictor?** Pearson r between cumulative SPEI and anomaly is only 0.13, mid-stage rain 0.11. Failure comes from combinations (a dry spell hurts where irrigation is low) plus structural vulnerability, so history features rank high.

**11. How did you handle class imbalance?** Class weights and SMOTE are available on the Classification page (SMOTE only on training folds, never validation/test). The champion uses neither: the alert threshold is chosen by cost (Decision controls) instead of rebalancing.

**12. What is the threshold and how is it chosen?** Amber at P ≥ 0.20, Red at P ≥ 0.40, chosen on 2000–2004 validation years. The cost slider shows the trade-off: if a miss costs 5× a false alarm, the cheapest threshold on the 2005–2022 backtest is ~0.22.

**13. Regression R² is ~0 — is the project useless?** The *size* of the yield shock is dominated by noise weather data cannot explain; yield *level* is predictable from history (R² ≈ 0.80 in the original project). The actionable question — "will it fail?" — is classification, which beats chance about 2× in PR-AUC on unseen years. I state this limitation openly.

**14. Why median/KNN/iterative imputation?** Models cannot read NaN. By hiding 5 % of known values and re-imputing, the model-based iterative imputer recovers them best (RMSE 0.40 std vs 0.81 KNN, 1.06 median). In the modelling pipeline the median imputer is fitted on training data only.

**15. What does PCA tell you?** 27 stage features compress to 8 components for 90 % of the variance: heavy redundancy. Failed and normal seasons overlap in PC1–PC2, so failure is not a simple linear cut.

**16. How were districts clustered?** K-means on 1990–2004 climate (rain, rain variability, temperatures, heat days, water balance, irrigated share). No yield is used, so zones cannot leak the label. Silhouette 0.364 at k = 3.

**17. How does "Check my crop" handle my sowing date?** The server re-slices the daily weather into the four stages shifted by your sowing date and variety duration, recomputes stage statistics, SPEI and z-scores against the district's own 1990–2004 climate, keeps history/state context as stored, and re-scores. It is an approximation because the model was trained with fixed calendar stages, and the screen says so.

**18. How is ₹ at risk computed?** P(failure) × typical drop if failing (from a second RF trained on failed seasons only) × normal yield × area × price. Default price is the 2025-26 MSP for common paddy (₹2,369/quintal) and is editable — check the currently notified MSP.

**19. Why deploy on Hugging Face Spaces?** It is free with 2 vCPU / 16 GB RAM, enough to train XGBoost and compute SHAP live; very small free tiers would likely run out of memory and static hosts cannot run scikit-learn. One Docker image serves API and UI from one URL.

**20. How does it scale?** Prediction is one forest evaluation (≈ 50–250 ms). Training is isolated in a queue (2 concurrent jobs, 90 s cap, per-IP rate limit, cached by config hash). The API is stateless apart from an in-process run store; for real scale move that and the feedback table to Redis/Postgres and run several replicas.

**21. How do you monitor the model?** `/health`, `/metrics` (requests, errors, p50/p95 latency, queue), PSI drift of 2026 inputs vs training years (22 of 68 features show a major shift — expected because it is a different season and recent lag features are filled differently), and a fairness audit by state and irrigation band.

**22. What are the ethical risks?** Over-trust (it must not be used alone to deny claims, loans or relief), unequal error costs (a miss hurts a farmer more than a false alarm hurts an officer), uneven performance across states and irrigation bands (recall 59 % irrigated vs ~70 % partial/rainfed on forward-chaining predictions), district averages hiding small farms. Privacy: no personal data; location is used in the browser only.

**23. What are the main limitations?** Holdout recall only ~47 %; no soil/pest/flood-duration/market data; district-level not field-level; fixed calendar stages; 2023–2026 yields unpublished so recent forecasts cannot be scored; SPEI recomputed from float16 weather differs by ~0.1 from the training panel.

**24. What would you do next?** Retrain as 2023+ yields are published; add satellite vegetation indices; add soil and flood data; quantify uncertainty (conformal prediction); calibrate per state.

**25. Is the data real?** Yes: ICRISAT and DES yields, IMD gridded weather, geoBoundaries shapes. Nothing is simulated. The 2026 weather is real IMD real-time data to 31 Oct 2026, but the 2026 *outcome* is unknown, so 2026 maps are forecasts.

**26. Why do you use old data (1990 onwards) for a 2026 forecast?** Two parts. (1) *Weather is current:* daily IMD weather runs to 31 Oct 2026, and 2026 features are built from it. (2) *Yields lag by design:* district yields are published with a delay, so the latest labelled year is 2022. The long history is needed because failures are rare: 1,479 failures in 10,774 seasons, and only 287 in 2016–2022, too few to learn from alone. The model is tested on the newest labelled years (2016–2022), which it never saw. The drought index keeps a fixed 1990–2004 reference so no tested year leaks into it. The Home page compares 2026 with the recent 2006–2025 average, and says so.

**27. Does "normal = 1990–2004" make 2026 look drier than it is?** It can, if the climate shifted, so for display the season story uses 2006–2025. The model's own features keep the fixed reference on purpose. Their purpose is a consistent ruler without leakage, not a claim about today's climate.
