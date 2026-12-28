# Week 2 - Weekly Assessment

Branch: `week2-weekly-assessment`

## Environment Setup (Windows PowerShell)
Because `venv` creation with pip can hang on this setup, create the environment without pip and enable system site-packages so the pre-installed Python 3.15 ML packages (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`) are visible:

```powershell
C:\Users\Dell\AppData\Local\Python\pythoncore-3.15-64\python.exe -m venv --without-pip venv
.\venv\Scripts\Activate.ps1
(Get-Content .\venv\pyvenv.cfg) -replace 'include-system-site-packages = false', 'include-system-site-packages = true' | Set-Content .\venv\pyvenv.cfg
```

Keep `venv/` and `artifacts/` out of Git via `.gitignore` (no secrets, keys, or `.env` files are committed).

## Task 1 - Concepts, Splits & Leakage
- **Script:** `src/task1_concepts_splits_leakage.py`
- **Dataset:** `data/loan_customers.csv`
- **Plot:** `outputs/task1_dt_overfitting.png`
- **Notes:** `reports/task1_notes.md`
- **Run:** `python src/task1_concepts_splits_leakage.py`
- **Observed results:** 60/20/20 stratified split (1200 / 400 / 400), Decision Tree val accuracy peaks around depth 5 (0.89) before overfitting, Logistic Regression 5-fold CV 0.84 +/- 0.01.

## Task 2 - Preprocessing, Features & Pipeline
- **Script:** `src/task2_preprocessing_pipeline.py`
- **Local artifact (ignored):** `artifacts/task2_pipeline.joblib`
- **Run:** `python src/task2_preprocessing_pipeline.py`
- **Observed results:** SimpleImputer pipeline CV accuracy 0.87 +/- 0.01, KNNImputer CV accuracy 0.87 +/- 0.01, sample predictions for 3 raw rows [1 0 1].

## Task 3 - Models: Supervised and Unsupervised
- **Script:** `src/task3_models_supervised_unsupervised.py`
- **Plot:** `outputs/task3_kmeans_elbow_silhouette.png`
- **Report:** `reports/task3_results.md`
- **Run:** `python src/task3_models_supervised_unsupervised.py`
- **Note:** `xgboost` was not installed in this environment, so `HistGradientBoostingClassifier` was used as the fallback for the 4th classifier.

| Model | Validation score |
|---|---|
| LogisticRegression (acc) | 0.8475 |
| DecisionTreeClassifier (acc) | 0.8975 |
| RandomForestClassifier (acc) | 0.9375 (OOB 0.9117) |
| HistGradientBoosting fallback (acc) | 0.9275 |
| LinearRegression (R2) | 0.9364 (RMSE 18567.8) |
| Ridge alpha=10 (R2) | 0.9367 (RMSE 18518.1) |
| Lasso alpha=50 (R2) | 0.9369 (RMSE 18497.1, 3/12 zero coefs) |
| K-Means k=3 (silhouette) | 0.4016 |

## Task 4 - Evaluation and Tuning
- **Script:** `src/task4_evaluation_tuning.py`
- **Plot:** `outputs/task4_roc_curves.png`
- **Report:** `reports/task4_results.md`
- **Run:** `python src/task4_evaluation_tuning.py`
- **Best model (test):** RandomForest (GridSearch) | ROC-AUC 0.8728 | F1 0.6441 | Acc 0.8950
- **Threshold tuning (recall >= 0.75):** 0.3600 (precision 0.7500, recall 0.7500)
- **Regression vs baseline (test):** MAE 13483.50, RMSE 17252.49, R2 0.9459 vs baseline (MAE 62232.43, RMSE 74188.92, R2 -0.0008)
