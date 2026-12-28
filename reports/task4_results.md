# Task 4 Results — Evaluation & Tuning

- **Best model:** RandomForest (GridSearch) | ROC-AUC 0.8728 | F1 0.6441 | Acc 0.8950
- **Regression: MAE 13483.50 RMSE 17252.49 R2 0.9459 vs baseline (MAE 62232.43, RMSE 74188.92, R2 -0.0008)**
- **Imbalance note:** Class distribution {0: 1621, 1: 379}: if 90% of loans are non-default, a dummy model predicting 0 everywhere gets 90% accuracy with 0 recall on defaults.
- **Threshold tuning (recall >= 0.75):** threshold=0.3600, precision=0.7500, recall=0.7500
- **RF GridSearch best params:** `{'clf__max_depth': 10, 'clf__max_features': 'sqrt', 'clf__min_samples_split': 2}` (CV AUC 0.9254)
- **HistGradientBoosting (fallback) RandomizedSearch best params:** `{'clf__min_samples_leaf': 10, 'clf__max_iter': 100, 'clf__max_depth': 5, 'clf__learning_rate': 0.2}` (CV AUC 0.9206)
- **ROC curves plot:** `outputs\task4_roc_curves.png`

## Validation Classifier Metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| LogisticRegression | 0.8475 | 0.7419 | 0.3026 | 0.4299 | 0.8237 |
| DecisionTree | 0.8975 | 0.8182 | 0.5921 | 0.6870 | 0.8303 |
| RandomForest | 0.9375 | 1.0000 | 0.6711 | 0.8031 | 0.9069 |