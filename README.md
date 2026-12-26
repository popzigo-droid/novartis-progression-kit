# Clinical Progression Prediction Starter Kit v1.0 (MIT)

Leakage-free, zero-dependency Python pipeline for right-censored landmark survival analysis (Day-99 landmark risk ranking with study-type domain stratification).

## Features

- **Exact Metrics (`src/metrics.py`)**: Harrell's C-index with right-censoring and tied risk/time handling (O(n log n) Fenwick implementation verified against brute-force pairwise oracle), Domain-Stratified C-index (`0.5 * C(study=1) + 0.5 * C(study=2)`), Kaplan-Meier survival estimator, IPCW Brier Score, Integrated Brier Score, ROC-AUC, PR-AUC, and Expected Calibration Error (ECE).
- **Leakage-Free Validation (`src/validation.py`)**: Patient-ID `StratifiedGroupKFold` with strict `isdisjoint` overlap assertions, right-censoring + study-type aware stratification, and train-vs-test domain-shift diagnostics (flagging zero-in-train / active-in-test features).
- **Clinical Oncology Feature Engineering (`src/features.py`)**: Strict Day-99 landmark cap on longitudinal records, delta/velocity/OLS slope aggregations, missingness indicators, ER/PR/HER2 biomarker interactions, stage/grade ratios, nonlinear age splines, and fit-inside-fold imputation/winsorization/scaling (`ClinicalPreprocessor`).
- **Models & Calibration (`src/models.py`)**: Regularized Cox Proportional Hazards (Breslow ties, damped Newton-Raphson), L2 Logistic Horizon model, Ridge time-proxy baseline, Platt & Isotonic (PAVA) calibration, `WeightedBlendEnsemble`, `RankSafeDomainShiftAdapter`, and optional lazy-import Kaggle wrappers for LightGBM, XGBoost, CatBoost, and `lifelines`.

## Quickstart (Offline, Zero External Dependencies)

```bash
python scripts/run_offline_benchmark.py
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
